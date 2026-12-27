### Recoil Neural AI (ONNX Runtime transformer policy)
#

set(mySourceDirRel         "src")
set(additionalSources      "")
set(additionalCompileFlags "")
set(additionalLibraries    "")

find_path(ONNXRUNTIME_INCLUDE_DIR
	NAMES onnxruntime_c_api.h
	PATHS
		"${CMAKE_SOURCE_DIR}/rts/lib/onnxruntime/include"
		/usr/include/onnxruntime
		/usr/local/include/onnxruntime
)

find_library(ONNXRUNTIME_LIBRARY
	NAMES onnxruntime
	PATHS
		/usr/lib/x86_64-linux-gnu
		/usr/lib/aarch64-linux-gnu
		/usr/lib
		/usr/local/lib
)

if (NOT ONNXRUNTIME_LIBRARY)
	find_file(ONNXRUNTIME_LIBRARY
		NAMES libonnxruntime.so.1.21 libonnxruntime.so.1.31.0 libonnxruntime.so
		PATHS
			/usr/lib/x86_64-linux-gnu
			/usr/lib/aarch64-linux-gnu
			/usr/lib
			/usr/local/lib
	)
endif ()

if (ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
	message(STATUS "RecoilNeuralAI: using ONNX Runtime ${ONNXRUNTIME_LIBRARY}")
	set(additionalCompileFlags "-I${ONNXRUNTIME_INCLUDE_DIR}")
	set(additionalLibraries "${ONNXRUNTIME_LIBRARY}")
	configure_native_skirmish_ai(mySourceDirRel additionalSources additionalCompileFlags additionalLibraries)
	if (TARGET RecoilNeuralAI)
		add_custom_command(TARGET RecoilNeuralAI POST_BUILD
			COMMAND ${CMAKE_COMMAND} -E copy_if_different
				"${CMAKE_CURRENT_SOURCE_DIR}/data/AIInfo.lua"
				"${CMAKE_CURRENT_BINARY_DIR}/data/AIInfo.lua"
			COMMAND ${CMAKE_COMMAND} -E copy_if_different
				"${CMAKE_CURRENT_SOURCE_DIR}/data/AIOptions.lua"
				"${CMAKE_CURRENT_BINARY_DIR}/data/AIOptions.lua"
		)
	endif ()
else ()
	message(STATUS "RecoilNeuralAI: ONNX Runtime not found; install libonnxruntime-dev or set ONNXRUNTIME_INCLUDE_DIR/ONNXRUNTIME_LIBRARY")
endif ()
