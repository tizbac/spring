/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "AIDataset.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <limits>
#include <unordered_set>

#include "Game/Players/Player.h"
#include "Game/Players/PlayerHandler.h"
#include "Game/SelectedUnitsHandler.h"
#include "Map/MetalMap.h"
#include "Map/ReadMap.h"
#include "Net/GameServer.h"
#include "Sim/Misc/GlobalConstants.h"
#include "Sim/Misc/Team.h"
#include "Sim/Misc/TeamHandler.h"
#include "Sim/Units/Unit.h"
#include "Sim/Units/UnitDef.h"
#include "Sim/Units/UnitDefHandler.h"
#include "Sim/Units/UnitHandler.h"
#include "Sim/Units/CommandAI/CommandAI.h"
#include "Sim/Weapons/WeaponDef.h"
#include "System/Config/ConfigHandler.h"
#include "System/FileSystem/FileSystem.h"
#include "System/LoadSave/DemoReader.h"
#include "System/Log/ILog.h"

CAIDataset aiDataset;

namespace {

template <typename T>
void WritePod(std::ofstream& out, const T& value)
{
	out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void WriteU8(std::ofstream& out, uint8_t value) { WritePod(out, value); }
void WriteU16(std::ofstream& out, uint16_t value) { WritePod(out, value); }
void WriteU32(std::ofstream& out, uint32_t value) { WritePod(out, value); }
void WriteI32(std::ofstream& out, int32_t value) { WritePod(out, value); }
void WriteF32(std::ofstream& out, float value) { WritePod(out, value); }

std::string JsonEscape(const std::string& in)
{
	std::string out;
	out.reserve(in.size() + 8);

	for (const unsigned char c: in) {
		switch (c) {
			case '"':  out += "\\\""; break;
			case '\\': out += "\\\\"; break;
			case '\b': out += "\\b"; break;
			case '\f': out += "\\f"; break;
			case '\n': out += "\\n"; break;
			case '\r': out += "\\r"; break;
			case '\t': out += "\\t"; break;
			default:
				if (c < 0x20 || c >= 0x80) {
					char buf[8];
					snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
					out += buf;
				} else {
					out.push_back((char)c);
				}
			break;
		}
	}

	return out;
}

std::string CleanCommandName(const std::string& in)
{
	std::string out;
	out.reserve(in.size());
	bool lastSpace = true;

	for (const unsigned char c: in) {
		if (c >= 0x20 && c < 0x7F) {
			out.push_back((char)c);
			lastSpace = (c == ' ');
		} else if ((c == '\n' || c == '\t' || c == '\r') && !lastSpace) {
			out.push_back(' ');
			lastSpace = true;
		}
	}

	while (!out.empty() && out.back() == ' ')
		out.pop_back();
	return out;
}

std::string HexEncode(const uint8_t* data, size_t len)
{
	static const char hex[] = "0123456789abcdef";
	std::string out;
	out.reserve(len * 2);

	for (size_t i = 0; i < len; ++i) {
		out.push_back(hex[(data[i] >> 4) & 0xF]);
		out.push_back(hex[data[i] & 0xF]);
	}

	return out;
}

float UnitWeaponDamage(const UnitDef* ud)
{
	if (ud == nullptr)
		return 0.0f;

	float best = 0.0f;

	for (unsigned int i = 0; i < MAX_WEAPONS_PER_UNIT && ud->HasWeapon(i); ++i) {
		const WeaponDef* wd = ud->weapons[i].def;

		if (wd == nullptr || wd->isShield)
			continue;

		const float shot = wd->damages.GetDefault() * std::max(1, wd->projectilespershot);
		best = std::max(best, shot);
	}

	return best;
}

bool CommandDescriptionIsMorph(const CCommandAI* cai, int cmdId)
{
	if (cai == nullptr)
		return false;

	for (const SCommandDescription* desc: cai->GetPossibleCommands()) {
		if (desc == nullptr || desc->id != cmdId)
			continue;
		if (desc->action == "morph" || desc->action.find("morph") != std::string::npos)
			return true;
	}
	return false;
}

bool CommandIsMorphForUnits(const std::vector<int>& selectedUnitIds, int cmdId)
{
	for (const int unitId: selectedUnitIds) {
		const CUnit* unit = unitHandler.GetUnit(unitId);
		if (unit != nullptr && CommandDescriptionIsMorph(unit->commandAI, cmdId))
			return true;
	}
	return false;
}

} // namespace


CAIDataset::~CAIDataset()
{
	CloseAll();
}

void CAIDataset::Configure(const std::string& outDir, int stride, int maxFrame, bool runMaxSpeed, bool allPlayers)
{
	outputRoot = FileSystem::StripTrailingSlashes(outDir);
	sampleStride = std::max(1, stride);
	maxFrames = std::max(0, maxFrame);
	maxSpeed = runMaxSpeed;
	extractAllPlayers = allPlayers;
	enabled = !outputRoot.empty();

	LOG("[AIDataset] configured: out=\"%s\" stride=%d maxFrames=%d maxSpeed=%d allPlayers=%d",
		outputRoot.c_str(), sampleStride, maxFrames, int(maxSpeed), int(extractAllPlayers));
}

void CAIDataset::SetQueuedReplays(std::vector<std::string> replays)
{
	queuedReplays = std::move(replays);
	queuedReplayIndex = 0;
}

std::string CAIDataset::PopQueuedReplay()
{
	if (!HasQueuedReplay())
		return {};

	return queuedReplays[queuedReplayIndex++];
}

std::string CAIDataset::SanitizeName(const std::string& name)
{
	std::string out;
	out.reserve(name.size());

	for (const unsigned char c: name) {
		if (std::isalnum(c) || c == '_' || c == '-' || c == '.') {
			out.push_back((char)c);
		} else {
			out.push_back('_');
		}
	}

	if (out.empty())
		out = "unnamed";

	if (out.size() > 80)
		out.resize(80);

	return out;
}

std::string CAIDataset::MakeGameDirName(const std::string& replayPath)
{
	std::string base = FileSystem::GetBasename(replayPath);
	if (base.empty())
		base = "replay";

	return SanitizeName(base);
}

void CAIDataset::WriteHeader(std::ofstream& out, int stride)
{
	static constexpr char magic[8] = {'A', 'I', 'T', 'R', 'A', 'I', 'N', '1'};
	out.write(magic, sizeof(magic));
	WriteU32(out, 2);
	WriteU32(out, (uint32_t)stride);
}

void CAIDataset::WriteMapFile(const std::string& path)
{
	const int heightW = mapDims.mapx;
	const int heightH = mapDims.mapy;
	const int metalW = metalMap.GetSizeX();
	const int metalH = metalMap.GetSizeZ();
	const float* heights = (readMap != nullptr) ? readMap->GetCenterHeightMapSynced() : nullptr;
	const unsigned char* metal = metalMap.GetDistributionMap();

	std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
	if (!out.is_open()) {
		LOG_L(L_WARNING, "[AIDataset] could not open map file \"%s\"", path.c_str());
		return;
	}

	float minHeight = 0.0f;
	float maxHeight = 0.0f;
	if (heights != nullptr && heightW > 0 && heightH > 0) {
		minHeight = heights[0];
		maxHeight = heights[0];
		for (int i = 1; i < heightW * heightH; ++i) {
			minHeight = std::min(minHeight, heights[i]);
			maxHeight = std::max(maxHeight, heights[i]);
		}
	}

	static constexpr char magic[8] = {'A', 'I', 'T', 'M', 'A', 'P', '0', '1'};
	out.write(magic, sizeof(magic));
	WriteU32(out, 1);
	WriteU32(out, (uint32_t)std::max(0, heightW));
	WriteU32(out, (uint32_t)std::max(0, heightH));
	WriteU32(out, (uint32_t)std::max(0, metalW));
	WriteU32(out, (uint32_t)std::max(0, metalH));
	WriteF32(out, minHeight);
	WriteF32(out, maxHeight);

	if (heights != nullptr && heightW > 0 && heightH > 0)
		out.write(reinterpret_cast<const char*>(heights), sizeof(float) * (size_t)heightW * heightH);

	if (metal != nullptr && metalW > 0 && metalH > 0)
		out.write(reinterpret_cast<const char*>(metal), (size_t)metalW * metalH);
}

void CAIDataset::WriteSample(std::ofstream& out, const SampleRecord& sample)
{
	WriteI32(out, sample.frame);
	WriteU32(out, (uint32_t)sample.units.size());
	WriteU32(out, (uint32_t)sample.commands.size());

	for (float resource: sample.resources)
		WriteF32(out, resource);

	for (const UnitRecord& u: sample.units) {
		WriteI32(out, u.unitId);
		WriteI32(out, u.unitDefId);
		WriteU8(out, u.relation);
		WriteU8(out, u.flags);
		WriteU16(out, 0);

		for (float v: u.pos)
			WriteF32(out, v);
		for (float v: u.vel)
			WriteF32(out, v);

		WriteF32(out, u.health);
		WriteF32(out, u.maxHealth);
		WriteF32(out, u.healthRatio);
		WriteF32(out, u.buildProgress);
		WriteF32(out, u.attackRange);
		WriteF32(out, u.attackPower);
		WriteF32(out, u.buildPower);

		for (int i = 0; i < UNIT_ORDER_SLOTS; ++i)
			WriteI32(out, u.orderCmdIds[i]);
		WriteI32(out, u.orderTargetUnitId);
		WriteF32(out, u.orderTargetPos[0]);
		WriteF32(out, u.orderTargetPos[1]);
		for (int i = 0; i < UNIT_ORDER_SLOTS; ++i)
			WriteU8(out, u.orderSlotFlags[i]);
		WriteU8(out, u.orderQueueCount);
		WriteU8(out, u.orderTargetKind);
		WriteU8(out, u.orderFlags);
		WriteU16(out, u.orderReserved);
	}

	for (const CommandRecord& c: sample.commands) {
		WriteI32(out, c.cmdId);
		WriteU8(out, c.options);
		WriteU8(out, c.numParams);
		WriteU16(out, c.flags);

		for (unsigned int i = 0; i < MAX_COMMAND_PARAMS; ++i)
			WriteF32(out, c.params[i]);

		WriteI32(out, c.targetUnitId);
		for (float v: c.targetPos)
			WriteF32(out, v);

		WriteU32(out, (uint32_t)c.selectedUnitIds.size());
		for (int32_t unitId: c.selectedUnitIds)
			WriteI32(out, unitId);
	}
}

void CAIDataset::WriteMetaJson(
	const std::string& path,
	const std::string& replayPath,
	const std::string& gameIdHex,
	int stride,
	const std::vector<unsigned char>& winners,
	const std::vector<PlayerWriter>& playerWriters,
	const std::unordered_map<int, std::string>& commandNames
) {
	std::ofstream out(path, std::ios::out | std::ios::trunc);

	if (!out.is_open()) {
		LOG_L(L_ERROR, "[AIDataset] could not open metadata file \"%s\"", path.c_str());
		return;
	}

	out << "{\n";
	out << "  \"format\": \"aitrain-v2\",\n";
	out << "  \"replay\": \"" << JsonEscape(replayPath) << "\",\n";
	out << "  \"game_id\": \"" << JsonEscape(gameIdHex) << "\",\n";
	out << "  \"stride\": " << stride << ",\n";
	out << "  \"map\": {\n";
	out << "    \"width\": " << (mapDims.mapx * SQUARE_SIZE) << ",\n";
	out << "    \"height\": " << (mapDims.mapy * SQUARE_SIZE) << ",\n";
	out << "    \"file\": \"map.bin\",\n";
	out << "    \"height_width\": " << mapDims.mapx << ",\n";
	out << "    \"height_height\": " << mapDims.mapy << ",\n";
	out << "    \"metal_width\": " << metalMap.GetSizeX() << ",\n";
	out << "    \"metal_height\": " << metalMap.GetSizeZ() << "\n";
	out << "  },\n";
	out << "  \"winning_ally_teams\": [";

	for (size_t i = 0; i < winners.size(); ++i) {
		if (i > 0)
			out << ", ";
		out << (int)winners[i];
	}

	out << "],\n";
	out << "  \"players\": [\n";

	for (size_t i = 0; i < playerWriters.size(); ++i) {
		const PlayerWriter& w = playerWriters[i];
		out << "    {\"num\": " << w.playerNum
		    << ", \"name\": \"" << JsonEscape(w.name)
		    << "\", \"team\": " << w.team
		    << ", \"ally_team\": " << w.allyTeam
		    << ", \"won\": " << (w.won ? "true" : "false")
		    << ", \"samples_file\": \"" << JsonEscape(w.relativeFile) << "\"}"
		    << ((i + 1 < playerWriters.size()) ? "," : "") << "\n";
	}

	out << "  ],\n";
	out << "  \"unit_defs\": [\n";

	const auto& unitDefs = unitDefHandler->GetUnitDefsVec();
	bool firstDef = true;
	auto isCommanderDef = [](const UnitDef& ud) {
		const auto it = ud.customParams.find("iscommander");
		if (it == ud.customParams.end())
			return false;
		const std::string value = it->second;
		return !(value == "0" || value == "false" || value == "False" || value == "FALSE");
	};

	for (size_t i = 1; i < unitDefs.size(); ++i) {
		const UnitDef& ud = unitDefs[i];

		if (!firstDef)
			out << ",\n";
		firstDef = false;

		out << "    {\"id\": " << ud.id
		    << ", \"name\": \"" << JsonEscape(ud.name)
		    << "\", \"human_name\": \"" << JsonEscape(ud.humanName)
		    << "\", \"health\": " << ud.health
		    << ", \"metal_cost\": " << ud.cost.metal
		    << ", \"energy_cost\": " << ud.cost.energy
		    << ", \"build_time\": " << ud.buildTime
		    << ", \"build_power\": " << (ud.IsBuilderUnit() ? ud.buildSpeed : 0.0f)
		    << ", \"build_speed\": " << ud.buildSpeed
		    << ", \"build_distance\": " << ud.buildDistance
		    << ", \"builder\": " << (ud.builder ? "true" : "false")
		    << ", \"can_attack\": " << (ud.CanAttack() ? "true" : "false")
		    << ", \"power\": " << ud.power
		    << ", \"attack_range\": " << ud.maxWeaponRange
		    << ", \"attack_power\": " << UnitWeaponDamage(&ud)
		    << ", \"xsize\": " << ud.xsize
		    << ", \"zsize\": " << ud.zsize
		    << ", \"can_move\": " << (ud.canmove ? "true" : "false")
		    << ", \"can_fly\": " << (ud.canfly ? "true" : "false")
		    << ", \"float_on_water\": " << (ud.floatOnWater ? "true" : "false")
		    << ", \"can_submerge\": " << (ud.canSubmerge ? "true" : "false")
		    << ", \"is_factory\": " << (ud.isFactory ? "true" : "false")
		    << ", \"is_commander\": " << (isCommanderDef(ud) ? "true" : "false")
		    << ", \"speed\": " << ud.speed
		    << "}";
	}

	out << "\n  ],\n";
	out << "  \"command_names\": {";
	{
		bool first = true;
		for (const auto& entry: commandNames) {
			if (entry.second.empty())
				continue;
			if (!first)
				out << ", ";
			first = false;
			out << "\"" << entry.first << "\": \"" << JsonEscape(entry.second) << "\"";
		}
	}
	out << "}\n";
	out << "}\n";
}

void CAIDataset::OnGameStart(const std::string& replayPath, CGameServer* server)
{
	if (!enabled)
		return;

	CloseAll();
	gameActive = false;
	collecting = false;
	stopRequested = false;

	replayFile = replayPath;
	gameId.clear();
	gameDir.clear();
	winningAllyTeams.clear();
	writers.clear();
	pending.clear();
	playerToWriter.clear();

	const CDemoReader* demo = (server != nullptr) ? server->GetDemoReader().get() : nullptr;

	if (demo == nullptr) {
		LOG("[AIDataset] not a replay; extraction skipped");
		return;
	}

	if (replayFile.empty())
		replayFile = demo->GetName();

	const DemoFileHeader& header = demo->GetFileHeader();
	gameId = HexEncode(header.gameID, sizeof(header.gameID));
	gameDir = outputRoot + "/" + MakeGameDirName(replayFile);

	if (!FileSystem::CreateDirectory(gameDir)) {
		LOG_L(L_ERROR, "[AIDataset] could not create output directory \"%s\"", gameDir.c_str());
		return;
	}

	winningAllyTeams = demo->GetWinningAllyTeams();

	if (winningAllyTeams.empty() && !extractAllPlayers) {
		LOG_L(L_WARNING, "[AIDataset] replay \"%s\" has no recorded winners; no winning-team data will be extracted", replayFile.c_str());
		return;
	}

	const int numPlayers = playerHandler.ActivePlayers();
	playerToWriter.assign(numPlayers, -1);

	for (int pnum = 0; pnum < numPlayers; ++pnum) {
		const CPlayer* player = playerHandler.Player(pnum);

		if (player == nullptr || player->spectator)
			continue;
		if (!teamHandler.IsValidTeam(player->team))
			continue;

		const int allyTeam = teamHandler.AllyTeam(player->team);
		const bool won = std::find(winningAllyTeams.begin(), winningAllyTeams.end(), (unsigned char)allyTeam) != winningAllyTeams.end();

		if (!won && !extractAllPlayers)
			continue;

		PlayerWriter writer;
		writer.playerNum = pnum;
		writer.team = player->team;
		writer.allyTeam = allyTeam;
		writer.won = won;
		writer.name = player->name;
		writer.relativeFile = "player_" + std::to_string(pnum) + "_" + SanitizeName(player->name) + "/samples.bin";

		const std::string playerDir = gameDir + "/player_" + std::to_string(pnum) + "_" + SanitizeName(player->name);

		if (!FileSystem::CreateDirectory(playerDir)) {
			LOG_L(L_ERROR, "[AIDataset] could not create player output directory \"%s\"", playerDir.c_str());
			continue;
		}

		writer.out.open(gameDir + "/" + writer.relativeFile, std::ios::out | std::ios::binary | std::ios::trunc);

		if (!writer.out.is_open()) {
			LOG_L(L_ERROR, "[AIDataset] could not open samples file for player %d", pnum);
			continue;
		}

		WriteHeader(writer.out, sampleStride);
		playerToWriter[pnum] = (int)writers.size();
		writers.push_back(std::move(writer));
	}

	pending.resize(writers.size());

	if (writers.empty()) {
		LOG_L(L_WARNING, "[AIDataset] replay \"%s\" has no active extractable players; extraction skipped", replayFile.c_str());
		return;
	}

	commandNames.clear();
	WriteMapFile(gameDir + "/map.bin");
	WriteMetaJson(gameDir + "/meta.json", replayFile, gameId, sampleStride, winningAllyTeams, writers, commandNames);

	gameActive = true;
	collecting = true;

	LOG("[AIDataset] extracting replay \"%s\" (%s) for players:", replayFile.c_str(), gameDir.c_str());
	for (const PlayerWriter& w: writers)
		LOG("[AIDataset]   player %d \"%s\" team=%d allyTeam=%d", w.playerNum, w.name.c_str(), w.team, w.allyTeam);
}

bool CAIDataset::CapturePlayer(PlayerWriter& writer, PendingSample& pending, int frameNum)
{
	pending.valid = false;
	pending.sample = SampleRecord();
	pending.sample.frame = frameNum;

	const int playerNum = writer.playerNum;

	if (playerNum < 0 || playerNum >= playerHandler.ActivePlayers())
		return false;

	const CPlayer* player = playerHandler.Player(playerNum);

	if (player == nullptr || player->spectator)
		return false;
	if (!teamHandler.IsValidTeam(player->team))
		return false;

	const int allyTeam = teamHandler.AllyTeam(player->team);
	const CTeam* team = teamHandler.Team(player->team);

	SampleRecord& sample = pending.sample;
	sample.resources[0] = team->res.metal;
	sample.resources[1] = team->res.energy;
	sample.resources[2] = team->resStorage.metal;
	sample.resources[3] = team->resStorage.energy;
	sample.resources[4] = team->resPrevIncome.metal;
	sample.resources[5] = team->resPrevIncome.energy;
	sample.resources[6] = team->resPrevPull.metal;
	sample.resources[7] = team->resPrevPull.energy;

	std::unordered_set<int> selected;

	if (playerNum < (int)selectedUnitsHandler.netSelected.size()) {
		const auto& sel = selectedUnitsHandler.netSelected[playerNum];
		selected.insert(sel.begin(), sel.end());
	}

	for (const CUnit* unit: unitHandler.GetActiveUnits()) {
		if (unit == nullptr || unit->isDead || unit->unitDef == nullptr)
			continue;

		const bool neutral = unit->IsNeutral();
		const bool own = (!neutral && unit->team == player->team);
		const bool allied = (!neutral && !own && teamHandler.AlliedTeams(unit->team, player->team));

		const uint8_t los = (allyTeam >= 0 && allyTeam < (int)unit->losStatus.size()) ? unit->losStatus[allyTeam] : 0;
		const bool inLos = allied || (own) || ((los & LOS_INLOS) != 0);
		const bool inRadar = allied || (own) || ((los & LOS_INRADAR) != 0);
		const bool prevLos = ((los & LOS_PREVLOS) != 0);

		if (!allied && !own && !inLos && !inRadar && !(unit->leavesGhost && prevLos))
			continue;

		UnitRecord rec;
		rec.unitId = unit->id;
		rec.unitDefId = unit->unitDef->id;

		if (neutral)
			rec.relation = 3;
		else if (own)
			rec.relation = 0;
		else if (allied)
			rec.relation = 1;
		else
			rec.relation = 2;

		uint8_t flags = 0;
		if (selected.find(unit->id) != selected.end())
			flags |= (1 << 0);
		if (unit->unitDef->CanAttack())
			flags |= (1 << 1);
		if (unit->beingBuilt)
			flags |= (1 << 2);
		if (unit->IsStunned())
			flags |= (1 << 3);
		if (neutral)
			flags |= (1 << 4);
		if (inLos)
			flags |= (1 << 5);
		if (inRadar)
			flags |= (1 << 6);
		if (unit->unitDef->IsBuilderUnit())
			flags |= (1 << 7);
		rec.flags = flags;

		const float3 pos = unit->GetErrorPos(allyTeam);
		rec.pos[0] = pos.x;
		rec.pos[1] = pos.y;
		rec.pos[2] = pos.z;
		rec.vel[0] = unit->speed.x;
		rec.vel[1] = unit->speed.y;
		rec.vel[2] = unit->speed.z;

		rec.health = unit->health;
		rec.maxHealth = unit->maxHealth;
		rec.healthRatio = (unit->maxHealth > 0.0f) ? (unit->health / unit->maxHealth) : 0.0f;
		rec.buildProgress = unit->buildProgress;
		rec.attackRange = std::max(unit->maxRange, unit->unitDef->maxWeaponRange);
		rec.attackPower = UnitWeaponDamage(unit->unitDef);
		rec.buildPower = unit->unitDef->IsBuilderUnit() ? unit->unitDef->buildSpeed : 0.0f;

		// Only capture our own command queue; enemy/allied queues must not leak
		// into the input state.
		if (own && unit->commandAI != nullptr) {
			const CCommandQueue& queue = unit->commandAI->commandQue;
			const size_t queueSize = queue.size();
			rec.orderQueueCount = (uint8_t)std::min<size_t>(queueSize, 255);
			for (int slot = 0; slot < UNIT_ORDER_SLOTS && (size_t)slot < queueSize; ++slot) {
				const int cmdId = queue[slot].GetID();
				rec.orderCmdIds[slot] = cmdId;
				if (CommandDescriptionIsMorph(unit->commandAI, cmdId))
					rec.orderSlotFlags[slot] |= 1;
			}

			if (!queue.empty()) {
				const Command& c = queue.front();
				int cpos = -1;
				if (c.IsObjectCommand(cpos) && cpos >= 0 && (unsigned int)cpos < c.GetNumParams()) {
					rec.orderTargetKind = 2;
					rec.orderTargetUnitId = (int32_t)c.GetParam(cpos);
					if (const CUnit* target = unitHandler.GetUnit(rec.orderTargetUnitId)) {
						rec.orderTargetPos[0] = target->midPos.x;
						rec.orderTargetPos[1] = target->midPos.z;
					}
				} else if (c.GetNumParams() >= 3) {
					const float3 pos = c.GetPos(0);
					rec.orderTargetKind = 1;
					rec.orderTargetPos[0] = pos.x;
					rec.orderTargetPos[1] = pos.z;
				}
			}
		}

		sample.units.push_back(rec);
	}

	pending.valid = true;
	return true;
}

void CAIDataset::CaptureAll(int frameNum)
{
	for (size_t i = 0; i < writers.size(); ++i)
		CapturePlayer(writers[i], pending[i], frameNum);
}

void CAIDataset::OnFrame(int frameNum)
{
	if (!enabled || !gameActive)
		return;

	if (frameNum < 0)
		return;

	if (maxFrames > 0 && frameNum >= maxFrames) {
		FinalizePending();
		collecting = false;
		stopRequested = true;
		return;
	}

	if ((frameNum % sampleStride) != 0)
		return;

	FinalizePending();
	CaptureAll(frameNum);
}

void CAIDataset::OnCommand(int playerNum, const Command& command)
{
	if (!enabled || !gameActive || !collecting)
		return;
	if (playerNum < 0 || playerNum >= (int)selectedUnitsHandler.netSelected.size())
		return;

	// CSelectedUnitsHandler::NetOrder ignores orders without a selection.
	const auto& selected = selectedUnitsHandler.netSelected[playerNum];
	if (selected.empty())
		return;

	OnCommandForUnits(playerNum, command, selected);
}

void CAIDataset::OnCommandForUnits(int playerNum, const Command& command, const std::vector<int>& selected)
{
	if (!enabled || !gameActive || !collecting)
		return;

	if (playerNum < 0 || playerNum >= (int)playerToWriter.size())
		return;

	const int writerIdx = playerToWriter[playerNum];

	if (writerIdx < 0 || writerIdx >= (int)pending.size())
		return;

	PendingSample& pendingSample = pending[writerIdx];

	if (!pendingSample.valid)
		return;

	const CPlayer* player = playerHandler.Player(playerNum);

	if (player == nullptr || player->spectator)
		return;

	if (selected.empty())
		return;

	CommandRecord rec;
	rec.cmdId = command.GetID();
	rec.options = command.GetOpts();
	rec.numParams = (uint8_t)std::min<unsigned int>(command.GetNumParams(), MAX_COMMAND_PARAMS);
	if (CommandIsMorphForUnits(selected, rec.cmdId)) {
		rec.flags |= 1;
	}
	if (commandNames.find(rec.cmdId) == commandNames.end()) {
		for (const int unitId: selected) {
			const CUnit* unit = unitHandler.GetUnit(unitId);
			if (unit == nullptr || unit->commandAI == nullptr)
				continue;
			for (const SCommandDescription* desc: unit->commandAI->GetPossibleCommands()) {
				if (desc == nullptr || desc->id != rec.cmdId)
					continue;
				const std::string rawName = !desc->name.empty() ? desc->name : desc->action;
				const std::string name = CleanCommandName(rawName);
				if (!name.empty())
					commandNames[rec.cmdId] = name;
				break;
			}
			if (commandNames.find(rec.cmdId) != commandNames.end())
				break;
		}
	}

	for (unsigned int i = 0; i < rec.numParams; ++i)
		rec.params[i] = command.GetParam(i);

	// Resolve a target unit for object commands (attack/guard/reclaim/etc).
	int cpos = -1;

	if (command.IsObjectCommand(cpos) && cpos >= 0 && (unsigned int)cpos < command.GetNumParams()) {
		rec.targetUnitId = (int32_t)command.GetParam(cpos);

		if (const CUnit* target = unitHandler.GetUnit(rec.targetUnitId)) {
			rec.targetPos[0] = target->midPos.x;
			rec.targetPos[1] = target->midPos.y;
			rec.targetPos[2] = target->midPos.z;
		}
	} else if (command.GetNumParams() >= 3) {
		const float3 pos = command.GetPos(0);
		rec.targetPos[0] = pos.x;
		rec.targetPos[1] = pos.y;
		rec.targetPos[2] = pos.z;
	}

	rec.selectedUnitIds.reserve(selected.size());
	for (int unitId: selected)
		rec.selectedUnitIds.push_back((int32_t)unitId);

	pendingSample.sample.commands.push_back(std::move(rec));
}

void CAIDataset::FinalizePending()
{
	for (size_t i = 0; i < pending.size() && i < writers.size(); ++i) {
		PendingSample& p = pending[i];

		if (!p.valid)
			continue;

		PlayerWriter& writer = writers[i];

		if (writer.out.is_open()) {
			WriteSample(writer.out, p.sample);
			writer.samples++;
			writer.commands += p.sample.commands.size();
		}

		p.valid = false;
		p.sample = SampleRecord();
	}
}

void CAIDataset::OnGameEnd()
{
	if (!enabled || !gameActive)
		return;

	FinalizePending();

	LOG("[AIDataset] finished replay \"%s\"", replayFile.c_str());

	WriteMetaJson(gameDir + "/meta.json", replayFile, gameId, sampleStride, winningAllyTeams, writers, commandNames);

	for (const PlayerWriter& w: writers) {
		LOG("[AIDataset]   player %d \"%s\": %llu samples, %llu commands",
			w.playerNum, w.name.c_str(),
			(unsigned long long)w.samples,
			(unsigned long long)w.commands);
	}

	CloseAll();
	gameActive = false;
	collecting = false;
	stopRequested = false;
}

void CAIDataset::CloseAll()
{
	for (PlayerWriter& w: writers) {
		if (w.out.is_open()) {
			w.out.flush();
			w.out.close();
		}
	}

	writers.clear();
	pending.clear();
	playerToWriter.clear();
}
