/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef AI_DATASET_H
#define AI_DATASET_H

#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "Sim/Units/CommandAI/Command.h"

class CGameServer;
class CPlayer;

/**
 * Headless replay -> imitation-learning dataset extractor.
 *
 * The extractor is driven from the main (client) thread. Every `stride`
 * simulation frames it captures, for each player on the winning ally team,
 * the game state visible to that player and the NETMSG_COMMAND orders that
 * arrive before the next sampled frame. Data is written to:
 *
 *   <outDir>/<game>/meta.json
 *   <outDir>/<game>/player_<num>_<name>/samples.bin
 *
 * See tools/aitrain/README.md for the binary schema.
 */
class CAIDataset
{
public:
	static constexpr int UNIT_ORDER_SLOTS = 3;

	CAIDataset() = default;
	~CAIDataset();

	void Configure(const std::string& outDir, int stride, int maxFrames, bool maxSpeed, bool allPlayers = false);

	bool IsEnabled() const { return enabled; }
	bool IsMaxSpeed() const { return maxSpeed; }
	bool IsGameActive() const { return gameActive; }
	bool WantsStop() const { return stopRequested; }

	void SetQueuedReplays(std::vector<std::string> replays);
	bool HasQueuedReplay() const { return queuedReplayIndex < queuedReplays.size(); }
	std::string PopQueuedReplay();

	/// Called from CGame::StartPlaying once the replay is loaded.
	void OnGameStart(const std::string& replayPath, CGameServer* server);

	/// Called at the end of CGame::SimFrame with the new simulation frame.
	void OnFrame(int frameNum);

	/// Called for every NETMSG_COMMAND order received from a player.
	void OnCommand(int playerNum, const Command& command);

	/// Called for LuaUI/AI unit commands (NETMSG_AICOMMAND*) with explicit units.
	void OnCommandForUnits(int playerNum, const Command& command, const std::vector<int>& unitIds);

	/// Called when the replay stream ended; flushes pending samples.
	void OnGameEnd();

private:
	struct UnitRecord {
		int32_t unitId = -1;
		int32_t unitDefId = 0;
		uint8_t relation = 0; // 0=self, 1=ally, 2=enemy, 3=neutral
		uint8_t flags = 0;
		float pos[3] = {0.0f, 0.0f, 0.0f};
		float vel[3] = {0.0f, 0.0f, 0.0f};
		float health = 0.0f;
		float maxHealth = 0.0f;
		float healthRatio = 0.0f;
		float buildProgress = 0.0f;
		float attackRange = 0.0f;
		float attackPower = 0.0f;
		float buildPower = 0.0f;

		// Per-unit active/queued commands (v2). Only captured for own units.
		int32_t orderCmdIds[UNIT_ORDER_SLOTS] = {};
		int32_t orderTargetUnitId = -1;
		float orderTargetPos[2] = {0.0f, 0.0f};
		uint8_t orderSlotFlags[UNIT_ORDER_SLOTS] = {};
		uint8_t orderQueueCount = 0;
		uint8_t orderTargetKind = 0; // 0=none, 1=position, 2=unit
		uint8_t orderFlags = 0;
		uint16_t orderReserved = 0;
	};

	struct CommandRecord {
		int32_t cmdId = 0;
		uint8_t options = 0;
		uint8_t numParams = 0;
		uint16_t flags = 0; // bit 0 = canonical/generalized morph command
		float params[MAX_COMMAND_PARAMS] = {};
		int32_t targetUnitId = -1;
		float targetPos[3] = {0.0f, 0.0f, 0.0f};
		std::vector<int32_t> selectedUnitIds;
	};

	struct SampleRecord {
		int32_t frame = -1;
		float resources[8] = {};
		std::vector<UnitRecord> units;
		std::vector<CommandRecord> commands;
	};

	struct PlayerWriter {
		int playerNum = -1;
		int team = -1;
		int allyTeam = -1;
		bool won = false;
		std::string name;
		std::string relativeFile;

		std::ofstream out;
		uint64_t samples = 0;
		uint64_t commands = 0;
	};

	struct PendingSample {
		bool valid = false;
		SampleRecord sample;
	};

private:
	static std::string SanitizeName(const std::string& name);
	static std::string MakeGameDirName(const std::string& replayPath);
	static void WriteHeader(std::ofstream& out, int stride);
	static void WriteSample(std::ofstream& out, const SampleRecord& sample);
	static void WriteMapFile(const std::string& path);
	static void WriteMetaJson(const std::string& path, const std::string& replayPath, const std::string& gameIdHex, int stride, const std::vector<unsigned char>& winners, const std::vector<PlayerWriter>& writers, const std::unordered_map<int, std::string>& commandNames);

	bool CapturePlayer(PlayerWriter& writer, PendingSample& pending, int frameNum);
	void CaptureAll(int frameNum);
	void FinalizePending();
	void CloseAll();

private:
	bool enabled = false;
	bool maxSpeed = false;
	bool extractAllPlayers = false;
	bool gameActive = false;
	bool collecting = false;
	bool stopRequested = false;

	std::string outputRoot;
	int sampleStride = 15;
	int maxFrames = 0;

	std::string gameDir;
	std::string replayFile;
	std::string gameId;

	std::vector<unsigned char> winningAllyTeams;
	std::vector<PlayerWriter> writers;
	std::vector<PendingSample> pending;
	std::vector<int> playerToWriter;

	std::vector<std::string> queuedReplays;
	size_t queuedReplayIndex = 0;
	std::unordered_map<int, std::string> commandNames;
};

extern CAIDataset aiDataset;

#endif // AI_DATASET_H
