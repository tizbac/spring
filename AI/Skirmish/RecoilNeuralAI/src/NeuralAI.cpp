/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "NeuralAI.h"

#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/AISEvents.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace {
constexpr int SQUARE_SIZE = 8;
constexpr int MAX_COMMANDS_PER_CALLBACK = 16;

bool IsAllDigits(const std::string& s)
{
	if (s.empty())
		return false;

	size_t start = (s[0] == '-' || s[0] == '+') ? 1 : 0;
	if (start == s.size())
		return false;

	for (size_t i = start; i < s.size(); ++i) {
		if (s[i] < '0' || s[i] > '9')
			return false;
	}
	return true;
}
} // namespace

CNeuralAI::CNeuralAI(int aiId_, const SSkirmishAICallback* callback)
	: aiId(aiId_)
	, cb(callback)
{}

CNeuralAI::~CNeuralAI()
{
	if (ort != nullptr) {
		if (ortSession != nullptr) { ort->ReleaseSession(ortSession); ortSession = nullptr; }
		if (ortSessionOptions != nullptr) { ort->ReleaseSessionOptions(ortSessionOptions); ortSessionOptions = nullptr; }
		if (ortMemoryInfo != nullptr) { ort->ReleaseMemoryInfo(ortMemoryInfo); ortMemoryInfo = nullptr; }
		if (ortEnv != nullptr) { ort->ReleaseEnv(ortEnv); ortEnv = nullptr; }
	}
}

std::string CNeuralAI::GetOption(const char* key, const char* def) const
{
	if (cb == nullptr || cb->SkirmishAI_OptionValues_getValueByKey == nullptr)
		return def ? std::string(def) : std::string();

	const char* value = cb->SkirmishAI_OptionValues_getValueByKey(aiId, key);
	if (value == nullptr || value[0] == '\0')
		return def ? std::string(def) : std::string();
	return std::string(value);
}

float CNeuralAI::GetOptionFloat(const char* key, float def) const
{
	const std::string value = GetOption(key, "");
	if (value.empty())
		return def;
	return std::strtof(value.c_str(), nullptr);
}

bool CNeuralAI::GetOptionBool(const char* key, bool def) const
{
	const std::string value = GetOption(key, "");
	if (value.empty())
		return def;
	return (value == "1" || value == "true" || value == "yes" || value == "on");
}

void CNeuralAI::Log(const std::string& message) const
{
	if (cb != nullptr && cb->Log_log != nullptr)
		cb->Log_log(aiId, message.c_str());
}

std::string CNeuralAI::ReadGameFile(const std::string& path) const
{
	if (cb == nullptr || cb->File_getSize == nullptr || cb->File_getContent == nullptr)
		return {};

	const int size = cb->File_getSize(aiId, path.c_str());
	if (size <= 0)
		return {};

	std::string buffer;
	buffer.resize(static_cast<size_t>(size));
	if (!cb->File_getContent(aiId, path.c_str(), buffer.data(), size))
		return {};
	return buffer;
}

std::string CNeuralAI::ReadDiskFile(const std::string& path)
{
	std::ifstream file(path, std::ios::in | std::ios::binary | std::ios::ate);
	if (!file.is_open())
		return {};

	const std::streamoff size = file.tellg();
	if (size <= 0)
		return {};
	file.seekg(0, std::ios::beg);

	std::string buffer;
	buffer.resize(static_cast<size_t>(size));
	if (!file.read(buffer.data(), size))
		return {};
	return buffer;
}

std::string CNeuralAI::DeriveMetaPath(const std::string& modelPath)
{
	constexpr const char* ext = ".onnx";
	const size_t pos = modelPath.size() >= 5 && modelPath.compare(modelPath.size() - 5, 5, ext) == 0
		? modelPath.size() - 5
		: modelPath.size();
	return modelPath.substr(0, pos) + "_meta.txt";
}

bool CNeuralAI::LoadMeta(const std::string& text)
{
	unitVocab.clear();
	commandVocab.clear();
	tokenToUnitId.clear();
	unitDictionary.clear();
	unitStatic.clear();

	std::istringstream stream(text);
	std::string line;
	while (std::getline(stream, line)) {
		if (line.empty())
			continue;

		std::istringstream ls(line);
		std::string tag;
		ls >> tag;

		if (tag == "FORMAT") {
			int version = 0;
			ls >> version;
			if (version != 1)
				return false;
		} else if (tag == "UNIT_FEATURE_DIM") {
			ls >> unitFeatureDim;
		} else if (tag == "GLOBAL_FEATURE_DIM") {
			ls >> globalFeatureDim;
		} else if (tag == "MAX_COMMANDS") {
			ls >> maxCommands;
		} else if (tag == "HISTORY_STEPS") {
			ls >> historySteps;
		} else if (tag == "UNKNOWN_UNIT_INDEX") {
			ls >> unknownUnitIndex;
		} else if (tag == "UNIT_VOCAB") {
			int idx = 0;
			std::string name;
			ls >> idx >> name;
			if (!name.empty())
				unitVocab[name] = idx;
		} else if (tag == "COMMAND_VOCAB") {
			int idx = 0;
			std::string token;
			ls >> idx >> token;
			if (idx >= 0 && !token.empty()) {
				if (static_cast<size_t>(idx) >= commandVocab.size())
					commandVocab.resize(idx + 1);
				commandVocab[idx] = token;
			}
		} else if (tag == "UNIT_TOKEN_ID") {
			int idx = 0, unitId = -1;
			ls >> idx >> unitId;
			if (idx >= 0) {
				if (static_cast<size_t>(idx) >= tokenToUnitId.size())
					tokenToUnitId.resize(idx + 1, -1);
				tokenToUnitId[idx] = unitId;
			}
		} else if (tag == "UNIT_STATIC") {
			std::string name;
			std::array<float, 8> vals = {};
			ls >> name;
			for (int i = 0; i < 8; ++i)
				ls >> vals[i];
			if (!name.empty())
				unitStatic[name] = vals;
		}
	}

	if (unitVocab.empty() || commandVocab.empty() || unitFeatureDim <= 0 || globalFeatureDim <= 0)
		return false;

	// Build the build-command name -> Techa unit-def id map from the token
	// vocabulary and the token -> unit-id table emitted by export_onnx.py.
	for (const auto& entry: unitVocab) {
		const int tokenIdx = entry.second;
		if (tokenIdx >= 0 && tokenIdx < static_cast<int>(tokenToUnitId.size()) && tokenToUnitId[tokenIdx] >= 0)
			unitDictionary[entry.first] = tokenToUnitId[tokenIdx];
	}

	for (auto& entry: unitStatic) {
		// nothing to do; validates values are finite
		for (float v: entry.second) {
			if (!std::isfinite(v))
				return false;
		}
	}
	return true;
}

bool CNeuralAI::InitOnnxRuntime(const std::string& modelBytes)
{
	if (modelBytes.empty())
		return false;

	ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
	if (ort == nullptr)
		return false;

	auto check = [this](OrtStatus* status, const char* what) -> bool {
		if (status == nullptr)
			return true;
		const char* msg = ort->GetErrorMessage(status);
		lastError = std::string(what) + ": " + (msg != nullptr ? msg : "unknown ONNX Runtime error");
		ort->ReleaseStatus(status);
		return false;
	};

	if (!check(ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "RecoilNeuralAI", &ortEnv), "CreateEnv"))
		return false;
	if (!check(ort->CreateSessionOptions(&ortSessionOptions), "CreateSessionOptions"))
		return false;
	if (!check(ort->SetIntraOpNumThreads(ortSessionOptions, 1), "SetIntraOpNumThreads"))
		return false;
	if (!check(ort->SetInterOpNumThreads(ortSessionOptions, 1), "SetInterOpNumThreads"))
		return false;
	if (!check(ort->SetSessionGraphOptimizationLevel(ortSessionOptions, ORT_ENABLE_ALL), "SetSessionGraphOptimizationLevel"))
		return false;
	if (!check(ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &ortMemoryInfo), "CreateCpuMemoryInfo"))
		return false;
	if (!check(ort->CreateSessionFromArray(ortEnv, modelBytes.data(), modelBytes.size(), ortSessionOptions, &ortSession), "CreateSessionFromArray"))
		return false;

	return true;
}

bool CNeuralAI::Init()
{
	if (cb == nullptr)
		return false;

	modelPath = GetOption("modelpath", "models/aitrain/model.onnx");
	metaPath = GetOption("metapath", "models/aitrain/model_meta.txt");
	decisionInterval = std::max(1, static_cast<int>(GetOptionFloat("decisioninterval", 15.0f)));
	maxUnits = std::max(1, static_cast<int>(GetOptionFloat("maxunits", 256.0f)));
	debug = GetOptionBool("debug", false);

	// Quick-testing override: load the ONNX model and metadata from host files
	// when RECOIL_NEURAL_ONNX (or RECOIL_NEURAL_MODEL) is set. The metadata path
	// can be overridden with RECOIL_NEURAL_META, otherwise the sibling
	// "<model>_meta.txt" (model.onnx -> model_meta.txt) is used.
	const char* envModel = std::getenv("RECOIL_NEURAL_ONNX");
	if (envModel == nullptr || envModel[0] == '\0')
		envModel = std::getenv("RECOIL_NEURAL_MODEL");

	std::string modelBytes;
	std::string metaText;
	std::string modelSource;
	std::string metaSource;

	if (envModel != nullptr && envModel[0] != '\0') {
		modelPath = envModel;
		const char* envMeta = std::getenv("RECOIL_NEURAL_META");
		metaPath = (envMeta != nullptr && envMeta[0] != '\0') ? std::string(envMeta) : DeriveMetaPath(modelPath);
		modelBytes = ReadDiskFile(modelPath);
		metaText = ReadDiskFile(metaPath);
		modelSource = "file (env)";
		metaSource = "file (env)";
	} else {
		modelBytes = ReadGameFile(modelPath);
		metaText = ReadGameFile(metaPath);
		modelSource = "game VFS";
		metaSource = "game VFS";
	}

	if (modelBytes.empty()) {
		Log("[RecoilNeuralAI] model not found (" + modelSource + "): " + modelPath);
		return false;
	}
	if (metaText.empty()) {
		Log("[RecoilNeuralAI] metadata not found (" + metaSource + "): " + metaPath);
		return false;
	}
	if (!LoadMeta(metaText)) {
		Log("[RecoilNeuralAI] invalid metadata: " + metaPath);
		return false;
	}
	if (!InitOnnxRuntime(modelBytes)) {
		Log("[RecoilNeuralAI] ONNX Runtime init failed: " + lastError);
		return false;
	}

	myTeam = cb->Game_getMyTeam(aiId);
	myAllyTeam = cb->Game_getMyAllyTeam(aiId);

	mapSqWidth = std::max(1, cb->Map_getWidth(aiId));
	mapSqHeight = std::max(1, cb->Map_getHeight(aiId));
	heightMap.resize(static_cast<size_t>(mapSqWidth) * mapSqHeight);
	if (!heightMap.empty())
		cb->Map_getHeightMap(aiId, heightMap.data(), static_cast<int>(heightMap.size()));

	const int numResources = std::max(0, cb->getResources(aiId));
	for (int i = 0; i < numResources; ++i) {
		const char* resName = cb->Resource_getName(aiId, i);
		if (resName == nullptr)
			continue;
		const std::string lower(resName);
		if (lower.find("metal") != std::string::npos)
			metalId = i;
		else if (lower.find("energy") != std::string::npos)
			energyId = i;
	}

	ready = true;
	Log("[RecoilNeuralAI] loaded model and metadata (" + modelSource + "): " + modelPath + " + " + metaPath);
	if (debug) {
		Log("[RecoilNeuralAI] units=" + std::to_string(unitVocab.size()) +
			" commands=" + std::to_string(commandVocab.size()) +
			" maxCommands=" + std::to_string(maxCommands) +
			" historySteps=" + std::to_string(historySteps) +
			" interval=" + std::to_string(decisionInterval));
	}
	return true;
}

void CNeuralAI::HandleEvent(int topic, const void* data)
{
	if (topic != EVENT_UPDATE || !ready)
		return;

	const auto* evt = static_cast<const SUpdateEvent*>(data);
	if (evt == nullptr)
		return;

	if (evt->frame < nextDecisionFrame)
		return;

	nextDecisionFrame = evt->frame + decisionInterval;
	OnUpdate(evt->frame);
}

float CNeuralAI::SafeLog(float value)
{
	return std::copysign(std::log1p(std::fabs(value)), value) / 10.0f;
}

float CNeuralAI::GroundHeight(float x, float z) const
{
	if (heightMap.empty())
		return 0.0f;
	const int sx = std::clamp(static_cast<int>(x / SQUARE_SIZE), 0, mapSqWidth - 1);
	const int sz = std::clamp(static_cast<int>(z / SQUARE_SIZE), 0, mapSqHeight - 1);
	return heightMap[static_cast<size_t>(sz) * mapSqWidth + sx];
}

void CNeuralAI::PushHistory(
	std::vector<int64_t>&& unitDefIds,
	std::vector<float>&& unitFeatures,
	std::vector<uint8_t>&& unitMask,
	std::vector<float>&& globalFeatures,
	int actionClass,
	float actionX,
	float actionY
) {
	if (historySteps <= 0)
		return;

	HistoryFrame frame;
	frame.unitDefIds = std::move(unitDefIds);
	frame.unitFeatures = std::move(unitFeatures);
	frame.unitMask = std::move(unitMask);
	frame.globalFeatures = std::move(globalFeatures);
	frame.actionClass = actionClass;
	frame.actionXY[0] = actionX;
	frame.actionXY[1] = actionY;
	historyFrames.push_back(std::move(frame));
	while (static_cast<int>(historyFrames.size()) > historySteps)
		historyFrames.pop_front();
}

bool CNeuralAI::IsTokenBuild(const std::string& token, std::string& name)
{
	static const std::string prefix = "build:";
	if (token.compare(0, prefix.size(), prefix) != 0)
		return false;
	name = token.substr(prefix.size());
	return !name.empty();
}

void CNeuralAI::OnUpdate(int frame)
{
	const int maxPossibleUnits = std::max(256, cb->Unit_getMax(aiId));
	std::vector<int> buffer(maxPossibleUnits);

	std::vector<int> ownUnits;
	std::vector<int> enemyUnits;
	std::vector<int> neutralUnits;
	std::vector<int> friendlyUnits;

	int count = cb->getTeamUnits(aiId, buffer.data(), static_cast<int>(buffer.size()));
	ownUnits.assign(buffer.begin(), buffer.begin() + std::max(0, count));

	count = cb->getFriendlyUnits(aiId, buffer.data(), static_cast<int>(buffer.size()));
	friendlyUnits.assign(buffer.begin(), buffer.begin() + std::max(0, count));

	count = cb->getEnemyUnitsInRadarAndLos(aiId, buffer.data(), static_cast<int>(buffer.size()));
	enemyUnits.assign(buffer.begin(), buffer.begin() + std::max(0, count));

	count = cb->getNeutralUnits(aiId, buffer.data(), static_cast<int>(buffer.size()));
	neutralUnits.assign(buffer.begin(), buffer.begin() + std::max(0, count));

	// Build the visible state in priority order: own, allied, enemy, neutral.
	struct EncodedUnit {
		int id;
		int relation;
		bool selected;
	};
	std::vector<EncodedUnit> allUnits;
	std::unordered_set<int> seenSet;

	auto addUnit = [&](int id, int relation, bool selected) {
		if (id < 0 || seenSet.count(id) != 0)
			return;
		seenSet.insert(id);
		allUnits.push_back({id, relation, selected});
	};

	for (int id: ownUnits)
		addUnit(id, 0, true);
	for (int id: friendlyUnits) {
		if (std::find(ownUnits.begin(), ownUnits.end(), id) != ownUnits.end())
			continue;
		addUnit(id, 1, false);
	}
	for (int id: enemyUnits)
		addUnit(id, 2, false);
	for (int id: neutralUnits) {
		if (std::find(enemyUnits.begin(), enemyUnits.end(), id) != enemyUnits.end())
			continue;
		addUnit(id, 3, false);
	}

	if (static_cast<int>(allUnits.size()) > maxUnits)
		allUnits.resize(maxUnits);

	const int n = static_cast<int>(allUnits.size());
	if (n == 0)
		return;

	const float mapWidthElmos = static_cast<float>(mapSqWidth * SQUARE_SIZE);
	const float mapHeightElmos = static_cast<float>(mapSqHeight * SQUARE_SIZE);
	const float invMapW = 1.0f / std::max(1.0f, mapWidthElmos);
	const float invMapH = 1.0f / std::max(1.0f, mapHeightElmos);

	std::vector<int64_t> unitDefIds(static_cast<size_t>(n), unknownUnitIndex);
	std::vector<float> unitFeatures(static_cast<size_t>(n) * unitFeatureDim, 0.0f);
	std::vector<uint8_t> unitMask(static_cast<size_t>(n), 1);
	std::vector<float> globalFeatures(static_cast<size_t>(globalFeatureDim), 0.0f);

	for (int i = 0; i < n; ++i) {
		const int uid = allUnits[i].id;
		const int defId = cb->Unit_getDef(aiId, uid);
		const char* defNamePtr = cb->UnitDef_getName(aiId, defId);
		const std::string defName = defNamePtr != nullptr ? defNamePtr : std::string();

		const auto vit = unitVocab.find(defName);
		unitDefIds[i] = (vit != unitVocab.end()) ? vit->second : unknownUnitIndex;

		std::array<float, 8> staticVals = {};
		const auto sit = unitStatic.find(defName);
		if (sit != unitStatic.end()) {
			staticVals = sit->second;
		} else {
			const float hp = cb->UnitDef_getHealth(aiId, defId);
			const float buildSpeed = cb->UnitDef_isBuilder(aiId, defId) ? cb->UnitDef_getBuildSpeed(aiId, defId) : 0.0f;
			staticVals = {
				SafeLog(hp),
				SafeLog(cb->UnitDef_getCost(aiId, defId, metalId)),
				SafeLog(cb->UnitDef_getCost(aiId, defId, energyId)),
				SafeLog(buildSpeed),
				0.0f,
				SafeLog(cb->UnitDef_getMaxWeaponRange(aiId, defId)),
				cb->UnitDef_isBuilder(aiId, defId) ? 1.0f : 0.0f,
				cb->UnitDef_isAbleToAttack(aiId, defId) ? 1.0f : 0.0f,
			};
		}

		float pos[3] = {};
		float vel[3] = {};
		cb->Unit_getPos(aiId, uid, pos);
		cb->Unit_getVel(aiId, uid, vel);

		const float health = std::max(0.0f, cb->Unit_getHealth(aiId, uid));
		const float maxHealth = std::max(0.0f, cb->Unit_getMaxHealth(aiId, uid));
		const float healthRatio = maxHealth > 0.0f ? health / maxHealth : 0.0f;
		const float buildProgress = std::clamp(cb->Unit_getBuildProgress(aiId, uid), 0.0f, 1.0f);
		const float attackRange = std::max(cb->Unit_getMaxRange(aiId, uid), cb->UnitDef_getMaxWeaponRange(aiId, defId));
		const bool canAttack = cb->UnitDef_isAbleToAttack(aiId, defId);
		const bool beingBuilt = cb->Unit_isBeingBuilt(aiId, uid);
		const bool stunned = cb->Unit_isParalyzed(aiId, uid);
		const bool isBuilder = cb->UnitDef_isBuilder(aiId, defId);
		const int relation = allUnits[i].relation;
		const bool selected = allUnits[i].selected;

		float* f = &unitFeatures[static_cast<size_t>(i) * unitFeatureDim];
		int col = 0;
		f[col++] = pos[0] * invMapW;
		f[col++] = std::clamp(pos[1] / 1024.0f, -4.0f, 4.0f);
		f[col++] = pos[2] * invMapH;
		f[col++] = std::clamp(vel[0] / 20.0f, -5.0f, 5.0f);
		f[col++] = std::clamp(vel[1] / 20.0f, -5.0f, 5.0f);
		f[col++] = std::clamp(vel[2] / 20.0f, -5.0f, 5.0f);
		f[col++] = std::clamp(healthRatio, 0.0f, 2.0f);
		f[col++] = buildProgress;
		f[col++] = std::log1p(std::max(0.0f, attackRange)) / 10.0f;
		f[col++] = staticVals[4]; // log1p(attack_power)/10 matches training
		f[col++] = staticVals[3]; // log1p(build_power)/10 matches training
		f[col++] = std::log1p(health) / 10.0f;
		for (int r = 0; r < 4; ++r)
			f[col++] = (relation == r) ? 1.0f : 0.0f;
		f[col++] = selected ? 1.0f : 0.0f;
		f[col++] = canAttack ? 1.0f : 0.0f;
		f[col++] = beingBuilt ? 1.0f : 0.0f;
		f[col++] = stunned ? 1.0f : 0.0f;
		f[col++] = 1.0f; // in LOS (visible units list)
		f[col++] = 1.0f; // in radar
		f[col++] = isBuilder ? 1.0f : 0.0f;
		for (int s = 0; s < 8; ++s)
			f[col++] = staticVals[s];
	}

	for (int i = 0; i < std::min(8, globalFeatureDim); ++i) {
		float value = 0.0f;
		switch (i) {
			case 0: value = cb->Game_getTeamResourceCurrent(aiId, myTeam, metalId); break;
			case 1: value = cb->Game_getTeamResourceCurrent(aiId, myTeam, energyId); break;
			case 2: value = cb->Game_getTeamResourceStorage(aiId, myTeam, metalId); break;
			case 3: value = cb->Game_getTeamResourceStorage(aiId, myTeam, energyId); break;
			case 4: value = cb->Game_getTeamResourceIncome(aiId, myTeam, metalId); break;
			case 5: value = cb->Game_getTeamResourceIncome(aiId, myTeam, energyId); break;
			case 6: value = cb->Game_getTeamResourcePull(aiId, myTeam, metalId); break;
			case 7: value = cb->Game_getTeamResourcePull(aiId, myTeam, energyId); break;
			default: break;
		}
		globalFeatures[i] = SafeLog(value);
	}

	const int64_t idsShape[2] = {1, n};
	const int64_t featShape[3] = {1, n, unitFeatureDim};
	const int64_t maskShape[2] = {1, n};
	const int64_t globalShape[2] = {1, globalFeatureDim};

	const int H = std::max(0, historySteps);
	std::vector<OrtValue*> inputValues(4 + (H > 0 ? 7 : 0), nullptr);
	OrtValue* outputValues[3] = {nullptr, nullptr, nullptr};

	auto releaseInputs = [this, &inputValues]() {
		for (auto*& value: inputValues) {
			if (value != nullptr) { ort->ReleaseValue(value); value = nullptr; }
		}
	};
	auto releaseOutputs = [this, &outputValues]() {
		for (auto*& value: outputValues) {
			if (value != nullptr) { ort->ReleaseValue(value); value = nullptr; }
		}
	};

	auto checkStatus = [this](OrtStatus* status, const char* what) -> bool {
		if (status == nullptr)
			return true;
		const char* msg = ort->GetErrorMessage(status);
		lastError = std::string(what) + ": " + (msg != nullptr ? msg : "unknown ONNX Runtime error");
		ort->ReleaseStatus(status);
		return false;
	};

	// Prepare the previous H decision states/actions if the model was trained
	// with history context.
	std::vector<int64_t> histIds;
	std::vector<float> histFeats;
	std::vector<uint8_t> histMask;
	std::vector<float> histGlobals;
	std::vector<int64_t> histActions;
	std::vector<float> histXY;
	std::vector<uint8_t> histValid;

	if (H > 0) {
		int histN = 1;
		for (const HistoryFrame& frame: historyFrames)
			histN = std::max(histN, static_cast<int>(frame.unitDefIds.size()));

		histIds.assign(static_cast<size_t>(H) * histN, 0);
		histFeats.assign(static_cast<size_t>(H) * histN * unitFeatureDim, 0.0f);
		histMask.assign(static_cast<size_t>(H) * histN, 0);
		histGlobals.assign(static_cast<size_t>(H) * globalFeatureDim, 0.0f);
		histActions.assign(static_cast<size_t>(H), 0);
		histXY.assign(static_cast<size_t>(H) * 2, 0.0f);
		histValid.assign(static_cast<size_t>(H), 0);

		const int firstSlot = H - static_cast<int>(historyFrames.size());
		for (int i = 0; i < static_cast<int>(historyFrames.size()); ++i) {
			const int slot = firstSlot + i;
			const HistoryFrame& frame = historyFrames[i];
			const int count = std::min(histN, static_cast<int>(frame.unitDefIds.size()));
			const size_t base = static_cast<size_t>(slot) * histN;
			for (int u = 0; u < count; ++u)
				histIds[base + u] = frame.unitDefIds[u];
			if (count > 0) {
				std::copy_n(frame.unitFeatures.begin(), static_cast<size_t>(count) * unitFeatureDim,
					histFeats.begin() + base * unitFeatureDim);
				std::copy_n(frame.unitMask.begin(), count, histMask.begin() + base);
			}
			for (int g = 0; g < std::min(globalFeatureDim, static_cast<int>(frame.globalFeatures.size())); ++g)
				histGlobals[static_cast<size_t>(slot) * globalFeatureDim + g] = frame.globalFeatures[g];
			histActions[slot] = frame.actionClass;
			histXY[static_cast<size_t>(slot) * 2 + 0] = frame.actionXY[0];
			histXY[static_cast<size_t>(slot) * 2 + 1] = frame.actionXY[1];
			histValid[slot] = 1;
		}
	}

	auto createTensor = [&](void* data, size_t bytes, const int64_t* shape, size_t len, ONNXTensorElementDataType type, OrtValue** out, const char* what) -> bool {
		return checkStatus(ort->CreateTensorWithDataAsOrtValue(ortMemoryInfo, data, bytes, shape, len, type, out), what);
	};

	bool created =
		createTensor(unitDefIds.data(), unitDefIds.size() * sizeof(int64_t), idsShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &inputValues[0], "input ids") &&
		createTensor(unitFeatures.data(), unitFeatures.size() * sizeof(float), featShape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inputValues[1], "input features") &&
		createTensor(unitMask.data(), unitMask.size() * sizeof(uint8_t), maskShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, &inputValues[2], "input mask") &&
		createTensor(globalFeatures.data(), globalFeatures.size() * sizeof(float), globalShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inputValues[3], "input global");

	std::vector<const char*> inputNames = {
		"unit_def_ids", "unit_features", "unit_mask", "global_features"
	};

	if (created && H > 0) {
		int histN = 1;
		for (const HistoryFrame& frame: historyFrames)
			histN = std::max(histN, static_cast<int>(frame.unitDefIds.size()));

		const int64_t histIdsShape[3] = {1, H, histN};
		const int64_t histFeatShape[4] = {1, H, histN, unitFeatureDim};
		const int64_t histMaskShape[3] = {1, H, histN};
		const int64_t histGlobalShape[3] = {1, H, globalFeatureDim};
		const int64_t histActionShape[2] = {1, H};
		const int64_t histXYShape[3] = {1, H, 2};
		const int64_t histValidShape[2] = {1, H};

		created =
			createTensor(histIds.data(), histIds.size() * sizeof(int64_t), histIdsShape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &inputValues[4], "input history ids") &&
			createTensor(histFeats.data(), histFeats.size() * sizeof(float), histFeatShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inputValues[5], "input history features") &&
			createTensor(histMask.data(), histMask.size() * sizeof(uint8_t), histMaskShape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, &inputValues[6], "input history mask") &&
			createTensor(histGlobals.data(), histGlobals.size() * sizeof(float), histGlobalShape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inputValues[7], "input history global") &&
			createTensor(histActions.data(), histActions.size() * sizeof(int64_t), histActionShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &inputValues[8], "input history actions") &&
			createTensor(histXY.data(), histXY.size() * sizeof(float), histXYShape, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inputValues[9], "input history xy") &&
			createTensor(histValid.data(), histValid.size() * sizeof(uint8_t), histValidShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, &inputValues[10], "input history valid");

		if (created) {
			inputNames.insert(inputNames.end(), {
				"history_unit_def_ids",
				"history_unit_features",
				"history_unit_mask",
				"history_global_features",
				"history_action_classes",
				"history_action_xy",
				"history_valid",
			});
		}
	}

	if (!created) {
		releaseInputs();
		return;
	}

	const char* outputNames[3] = {"command_logits", "target_xy", "target_unit_logits"};
	const bool ran = checkStatus(ort->Run(ortSession, nullptr, inputNames.data(), inputValues.data(), inputValues.size(), outputNames, 3, outputValues), "Run");
	releaseInputs(); // inputs can be released after Run returns

	if (!ran) {
		releaseOutputs();
		return;
	}

	float* cmdLogits = nullptr;
	float* targetXY = nullptr;
	float* unitLogits = nullptr;
	const bool gotOutputs =
		checkStatus(ort->GetTensorMutableData(outputValues[0], reinterpret_cast<void**>(&cmdLogits)), "output logits") &&
		checkStatus(ort->GetTensorMutableData(outputValues[1], reinterpret_cast<void**>(&targetXY)), "output xy") &&
		checkStatus(ort->GetTensorMutableData(outputValues[2], reinterpret_cast<void**>(&unitLogits)), "output unit logits");

	if (!gotOutputs || cmdLogits == nullptr || targetXY == nullptr || unitLogits == nullptr) {
		releaseOutputs();
		return;
	}

	std::vector<int> idleOwnUnits;
	for (int uid: ownUnits) {
		if (cb->Unit_isBeingBuilt(aiId, uid))
			continue;
		if (cb->Unit_getCurrentCommands(aiId, uid) > 0)
			continue;
		idleOwnUnits.push_back(uid);
	}

	const int numCommandClasses = static_cast<int>(commandVocab.size());
	int firstActionClass = 0;
	float firstActionX = 0.0f;
	float firstActionZ = 0.0f;

	for (int slot = 0; slot < maxCommands; ++slot) {
		const float* slotLogits = cmdLogits + slot * numCommandClasses;
		int bestClass = 0;
		for (int c = 1; c < numCommandClasses; ++c) {
			if (slotLogits[c] > slotLogits[bestClass])
				bestClass = c;
		}
		if (bestClass == 0)
			break; // NOOP / end of command sequence

		const std::string& token = commandVocab[bestClass];
		if (token.empty())
			continue;

		const float* slotXY = targetXY + slot * 2;
		const float nx = std::clamp(slotXY[0], 0.0f, 1.0f);
		const float nz = std::clamp(slotXY[1], 0.0f, 1.0f);
		if (slot == 0) {
			firstActionClass = bestClass;
			firstActionX = nx;
			firstActionZ = nz;
		}
		const float tx = nx * mapWidthElmos;
		const float tz = nz * mapHeightElmos;
		const float targetPos[3] = {tx, GroundHeight(tx, tz), tz};

		const float* slotUnit = unitLogits + slot * n;
		int bestUnitIdx = 0;
		for (int u = 1; u < n; ++u) {
			if (slotUnit[u] > slotUnit[bestUnitIdx])
				bestUnitIdx = u;
		}
		const int targetUnitId = allUnits[bestUnitIdx].id;

		IssueCommandsForToken(token, targetUnitId, targetPos, frame, idleOwnUnits);
	}

	releaseOutputs();

	// Keep the state of decision frames where a command was actually
	// predicted/sent (history is a ring of the last H command events).
	if (H > 0 && firstActionClass != 0) {
		PushHistory(
			std::move(unitDefIds),
			std::move(unitFeatures),
			std::move(unitMask),
			std::move(globalFeatures),
			firstActionClass,
			firstActionX,
			firstActionZ
		);
	}
}

void CNeuralAI::IssueCommandsForToken(const std::string& token, int targetUnitId, const float targetPos[3], int frame, const std::vector<int>& idleOwnUnits)
{
	if (idleOwnUnits.empty())
		return;

	const int timeOut = frame + 450;
	int issued = 0;

	auto sendCommand = [&](int topic, void* cmd) -> bool {
		const int ret = cb->Engine_handleCommand(aiId, COMMAND_TO_ID_ENGINE, -1, topic, cmd);
		if (ret == 0)
			issued++;
		return ret == 0;
	};

	std::string buildName;
	if (IsTokenBuild(token, buildName)) {
		const auto it = unitDictionary.find(buildName);
		if (it == unitDictionary.end())
			return;
		const int buildDefId = it->second;

		for (int uid: idleOwnUnits) {
			const int defId = cb->Unit_getDef(aiId, uid);
			if (!cb->UnitDef_isBuilder(aiId, defId))
				continue;

			SBuildUnitCommand cmd = {};
			cmd.unitId = uid;
			cmd.groupId = -1;
			cmd.options = 0;
			cmd.timeOut = timeOut;
			cmd.toBuildUnitDefId = buildDefId;
			cmd.buildPos_posF3 = const_cast<float*>(targetPos);
			cmd.facing = UNIT_COMMAND_BUILD_NO_FACING;
			if (sendCommand(COMMAND_UNIT_BUILD, &cmd))
				break;
		}
		if (debug)
			Log("[RecoilNeuralAI] build " + buildName + " -> " + std::to_string(issued));
		return;
	}

	if (token.compare(0, 4, "cmd:") != 0)
		return;
	const std::string idStr = token.substr(4);
	if (!IsAllDigits(idStr))
		return;
	const int cmdId = std::atoi(idStr.c_str());
	if (cmdId < 0)
		return;

	for (int uid: idleOwnUnits) {
		if (issued >= MAX_COMMANDS_PER_CALLBACK)
			break;

		switch (cmdId) {
			case 10: { // CMD_MOVE
				SMoveUnitCommand cmd = {};
				cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
				cmd.toPos_posF3 = const_cast<float*>(targetPos);
				sendCommand(COMMAND_UNIT_MOVE, &cmd);
			} break;
			case 15: { // CMD_PATROL
				SPatrolUnitCommand cmd = {};
				cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
				cmd.toPos_posF3 = const_cast<float*>(targetPos);
				sendCommand(COMMAND_UNIT_PATROL, &cmd);
			} break;
			case 16: { // CMD_FIGHT
				SFightUnitCommand cmd = {};
				cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
				cmd.toPos_posF3 = const_cast<float*>(targetPos);
				sendCommand(COMMAND_UNIT_FIGHT, &cmd);
			} break;
			case 20: { // CMD_ATTACK
				if (targetUnitId >= 0) {
					SAttackUnitCommand cmd = {};
					cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
					cmd.toAttackUnitId = targetUnitId;
					sendCommand(COMMAND_UNIT_ATTACK, &cmd);
				} else {
					SAttackAreaUnitCommand cmd = {};
					cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
					cmd.toAttackPos_posF3 = const_cast<float*>(targetPos);
					cmd.radius = 64.0f;
					sendCommand(COMMAND_UNIT_ATTACK_AREA, &cmd);
				}
			} break;
			case 21: { // CMD_AREA_ATTACK
				SAttackAreaUnitCommand cmd = {};
				cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
				cmd.toAttackPos_posF3 = const_cast<float*>(targetPos);
				cmd.radius = 128.0f;
				sendCommand(COMMAND_UNIT_ATTACK_AREA, &cmd);
			} break;
			case 25: { // CMD_GUARD
				if (targetUnitId < 0)
					break;
				SGuardUnitCommand cmd = {};
				cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
				cmd.toGuardUnitId = targetUnitId;
				sendCommand(COMMAND_UNIT_GUARD, &cmd);
			} break;
			case 40: { // CMD_REPAIR
				if (targetUnitId < 0)
					break;
				SRepairUnitCommand cmd = {};
				cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
				cmd.toRepairUnitId = targetUnitId;
				sendCommand(COMMAND_UNIT_REPAIR, &cmd);
			} break;
			case 90: { // CMD_RECLAIM
				if (targetUnitId < 0)
					break;
				SReclaimUnitUnitCommand cmd = {};
				cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
				cmd.toReclaimUnitId = targetUnitId;
				sendCommand(COMMAND_UNIT_RECLAIM_UNIT, &cmd);
			} break;
			case 0: { // CMD_STOP
				SStopUnitCommand cmd = {};
				cmd.unitId = uid; cmd.groupId = -1; cmd.options = 0; cmd.timeOut = timeOut;
				sendCommand(COMMAND_UNIT_STOP, &cmd);
			} break;
			default:
				break;
		}
	}

	if (debug)
		Log("[RecoilNeuralAI] cmd=" + token + " units=" + std::to_string(issued));
}
