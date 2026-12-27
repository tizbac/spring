local options = {
	{
		key     = 'modelpath',
		name    = 'ONNX model path in game VFS',
		desc    = 'Path relative to the game data archives, e.g. models/aitrain/model.onnx',
		type    = 'string',
		def     = 'models/aitrain/model.onnx',
	},
	{
		key     = 'metapath',
		name    = 'Model metadata path in game VFS',
		desc    = 'Path relative to the game data archives, e.g. models/aitrain/model_meta.txt',
		type    = 'string',
		def     = 'models/aitrain/model_meta.txt',
	},
	{
		key     = 'decisioninterval',
		name    = 'Decision interval (frames)',
		desc    = 'Run the transformer policy every N simulation frames. Matches extraction stride (default 15).',
		type    = 'number',
		def     = 15,
		min     = 1,
		max     = 300,
		step    = 1,
	},
	{
		key     = 'maxunits',
		name    = 'Max units encoded per inference',
		desc    = 'Maximum number of visible units passed to the transformer (default 256).',
		type    = 'number',
		def     = 256,
		min     = 8,
		max     = 2048,
		step    = 1,
	},
	{
		key     = 'debug',
		name    = 'Debug logging',
		desc    = 'Log model loading, decisions, and issued commands to the engine log.',
		type    = 'bool',
		def     = false,
	},
}

return options
