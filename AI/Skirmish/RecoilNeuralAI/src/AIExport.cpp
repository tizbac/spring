/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#include "AIExport.h"

#include "ExternalAI/Interface/AISEvents.h"
#include "NeuralAI.h"

#include <exception>
#include <map>
#include <memory>

namespace {
	std::map<int, std::unique_ptr<CNeuralAI>> g_ais;
}

EXPORT(int) init(int skirmishAIId, const struct SSkirmishAICallback* innerCallback)
{
	try {
		auto ai = std::make_unique<CNeuralAI>(skirmishAIId, innerCallback);
		if (!ai->Init())
			return 1;
		g_ais[skirmishAIId] = std::move(ai);
		return 0;
	} catch (...) {
		return 2;
	}
}

EXPORT(int) release(int skirmishAIId)
{
	try {
		g_ais.erase(skirmishAIId);
		return 0;
	} catch (...) {
		return 1;
	}
}

EXPORT(int) handleEvent(int skirmishAIId, int topic, const void* data)
{
	try {
		const auto it = g_ais.find(skirmishAIId);
		if (it == g_ais.end())
			return 1;
		it->second->HandleEvent(topic, data);
		return 0;
	} catch (...) {
		return 1;
	}
}
