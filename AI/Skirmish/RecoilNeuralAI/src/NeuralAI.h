/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef _RECOIL_NEURAL_AI_H
#define _RECOIL_NEURAL_AI_H

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include "ExternalAI/Interface/SSkirmishAICallback.h"
#include "onnxruntime_c_api.h"

class CNeuralAI
{
public:
	CNeuralAI(int aiId, const SSkirmishAICallback* callback);
	~CNeuralAI();

	bool Init();
	void HandleEvent(int topic, const void* data);

private:
	bool LoadMeta(const std::string& text);
	bool InitOnnxRuntime(const std::string& modelBytes);
	std::string ReadGameFile(const std::string& path) const;
	static std::string ReadDiskFile(const std::string& path);
	static std::string DeriveMetaPath(const std::string& modelPath);
	std::string GetOption(const char* key, const char* def) const;
	float GetOptionFloat(const char* key, float def) const;
	bool GetOptionBool(const char* key, bool def) const;

	void Log(const std::string& message) const;
	void OnUpdate(int frame);
	void RunInference(int frame);
	void IssueCommandsForToken(const std::string& token, int targetUnitId, const float targetPos[3],
		const float* buildFeatures, int frame, const std::vector<int>& idleOwnUnits);
	float GroundHeight(float x, float z) const;
	void SampleTerrain(float x, float z, float out[4]) const;
	void BuildMapFeatures();
	int OrderTokenIndex(int cmdId, int unitId) const;
	int SelectBuildTarget(int builderUnitId, const float* buildFeatures) const;
	std::vector<float> BuildFeaturesForDef(int defId) const;
	int FindMorphCommand(int unitId) const;
	bool IsCommanderDef(int defId) const;

	struct HistoryFrame {
		std::vector<int64_t> unitDefIds;
		std::vector<float> unitFeatures;
		std::vector<int64_t> unitOrderIds;
		std::vector<uint8_t> unitMask;
		std::vector<float> globalFeatures;
		int actionClass = 0;
		float actionXY[2] = {0.0f, 0.0f};
	};
	void PushHistory(std::vector<int64_t>&& unitDefIds, std::vector<float>&& unitFeatures,
		std::vector<int64_t>&& unitOrderIds, std::vector<uint8_t>&& unitMask,
		std::vector<float>&& globalFeatures,
		int actionClass, float actionX, float actionY);

	static float SafeLog(float value);
	static bool IsTokenBuild(const std::string& token, std::string& name);
	static int CommandObjectParamIndex(int cmdId, int numParams);

private:
	int aiId = -1;
	const SSkirmishAICallback* cb = nullptr;

	std::string modelPath;
	std::string metaPath;
	int decisionInterval = 15;
	int maxUnits = 256;
	bool debug = false;

	// model metadata parsed from model_meta.txt
	int unitFeatureDim = 31;
	int globalFeatureDim = 8;
	int maxCommands = 4;
	int historySteps = 0;
	int unknownUnitIndex = 1;
	int unitOrderSlots = 0;
	int mapGridSize = 0;
	int mapFeatureDim = 0;
	int buildFeatureDim = 0;
	std::deque<HistoryFrame> historyFrames;
	std::unordered_map<std::string, int> unitVocab;
	std::vector<std::string> commandVocab;
	std::unordered_map<std::string, int> commandTokenToIndex;
	std::vector<int> tokenToUnitId;
	std::unordered_map<std::string, int> unitDictionary;
	std::unordered_map<std::string, std::array<float, 8>> unitStatic;
	std::unordered_map<std::string, std::vector<float>> unitBuildFeatures;
	std::unordered_map<std::string, bool> unitCommander;

	// runtime / map info
	int mapSqWidth = 0;
	int mapSqHeight = 0;
	std::vector<float> heightMap;
	float mapMinHeight = 0.0f;
	float mapMaxHeight = 0.0f;
	std::vector<uint8_t> metalMap;
	int metalMapWidth = 0;
	int metalMapHeight = 0;
	std::vector<float> mapFeatures;
	bool mapFeaturesValid = false;
	int metalId = 0;
	int energyId = 1;
	int myTeam = -1;
	int myAllyTeam = -1;

	// ONNX Runtime
	const OrtApi* ort = nullptr;
	OrtEnv* ortEnv = nullptr;
	OrtSessionOptions* ortSessionOptions = nullptr;
	OrtSession* ortSession = nullptr;
	OrtMemoryInfo* ortMemoryInfo = nullptr;

	bool ready = false;
	int nextDecisionFrame = 0;
	std::string lastError;
};

#endif // _RECOIL_NEURAL_AI_H
