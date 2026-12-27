/* This file is part of the Spring engine (GPL v2 or later), see LICENSE.html */

#ifndef _RECOIL_NEURAL_AI_EXPORT_H
#define _RECOIL_NEURAL_AI_EXPORT_H

#if !defined BUILDING_SKIRMISH_AI
#	error BUILDING_SKIRMISH_AI should be defined when building Skirmish AIs
#endif
#if !defined BUILDING_AI
#	error BUILDING_AI should be defined when building Skirmish AIs
#endif
#if defined BUILDING_AI_INTERFACE
#	error BUILDING_AI_INTERFACE should not be defined when building Skirmish AIs
#endif

#include "ExternalAI/Interface/aidefines.h"

struct SSkirmishAICallback;

EXPORT(int) init(int skirmishAIId, const struct SSkirmishAICallback* innerCallback);
EXPORT(int) release(int skirmishAIId);
EXPORT(int) handleEvent(int skirmishAIId, int topic, const void* data);

#endif // _RECOIL_NEURAL_AI_EXPORT_H
