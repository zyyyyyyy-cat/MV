from yacs.config import CfgNode as CN

_C = CN()

# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
_C.MODEL = CN()
_C.MODEL.DEVICE_ID = '0'
_C.MODEL.NAME = 'transformer'
# OpenAI CLIP ViT-B/16 checkpoint (ViT-B-16.pt). Initializes the visual encoder
# and, when TGVA is enabled, the frozen text encoder.
_C.MODEL.PRETRAIN_PATH = ''
_C.MODEL.STRIDE_SIZE = [16, 16]
_C.MODEL.DROP_PATH = 0.1
_C.MODEL.DROP_OUT = 0.0
_C.MODEL.ATT_DROP_RATE = 0.0

# Modality-Aware Positional Residual Correction (MPRC, Sec. 3.2).
# One zero-initialized residual per modality and transformer block.
_C.MODEL.MPRC = False

# Text-Guided View Alignment (TGVA, Sec. 3.3).
_C.MODEL.TGVA = False
# Every 'X' in the template is a learnable slot: the first holds the view
# embedding a_v, the second the modality embedding b_m, and the remaining
# TGVA_N_CTX slots hold the shared context vectors c_1..c_K.
_C.MODEL.TGVA_TEMPLATE = 'a photo of a X view X person with X X X X .'
_C.MODEL.TGVA_N_CTX = 4
# Words used to initialize a_v and b_m. The order of TGVA_MODALITY_WORDS must
# follow DATASETS.MODALITIES.
_C.MODEL.TGVA_VIEW_WORDS = ['aerial', 'ground']
_C.MODEL.TGVA_MODALITY_WORDS = ['rgb', 'infrared', 'thermal']

# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
_C.INPUT = CN()
_C.INPUT.SIZE_TRAIN = [256, 128]
_C.INPUT.SIZE_TEST = [256, 128]
# Random horizontal flip probability
_C.INPUT.PROB = 0.5
# Random erasing probability
_C.INPUT.RE_PROB = 0.5
_C.INPUT.PADDING = 10
# CLIP image normalization
_C.INPUT.PIXEL_MEAN = [0.48145466, 0.4578275, 0.40821073]
_C.INPUT.PIXEL_STD = [0.26862954, 0.26130258, 0.27577711]

# -----------------------------------------------------------------------------
# DATASETS
# -----------------------------------------------------------------------------
_C.DATASETS = CN()
# Folder that contains the dataset directory
_C.DATASETS.ROOT_DIR = '/data'
# Dataset directory under ROOT_DIR: 'WHU-MARS' (WHU-MARS-1000) or 'WHU-MARS-2337'
_C.DATASETS.SUBDIR = 'WHU-MARS'
# 'ALL': the AS-ReID protocol. 'GD': ground and daytime query/gallery only
# (WHU-MARS-1000-GD); it restricts evaluation and never the training set.
_C.DATASETS.PROTOCOL = 'ALL'
# Modality folders under train/, query/ and test/
_C.DATASETS.MODALITIES = ['RGB', 'IR', 'Thermal']
# Zero-based ids of the aerial cameras (c6 and c7 in WHU-MARS file names)
_C.DATASETS.AERIAL_CAMS = [5, 6]

# -----------------------------------------------------------------------------
# DATALOADER
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
_C.DATALOADER.NUM_WORKERS = 8
# Images per identity and modality in a batch
_C.DATALOADER.NUM_INSTANCE = 4

# -----------------------------------------------------------------------------
# SOLVER
# -----------------------------------------------------------------------------
_C.SOLVER = CN()
_C.SOLVER.MAX_EPOCHS = 60
# Learning rate of the newly introduced parameters (MPRC residuals, BNNeck,
# identity classifier, TGVA prompt vectors)
_C.SOLVER.BASE_LR = 3.5e-4
# Learning rate of the pre-trained CLIP image encoder
_C.SOLVER.PRETRAINED_LR = 5e-6
_C.SOLVER.WEIGHT_DECAY = 1e-4
_C.SOLVER.WEIGHT_DECAY_BIAS = 1e-4
# Linear warm-up over this many iterations, then cosine decay per iteration
_C.SOLVER.WARMUP_ITERS = 100
# Warm-up start and cosine floor, as fractions of each group's peak lr
_C.SOLVER.WARMUP_LR_FACTOR = 0.01
_C.SOLVER.LR_MIN_FACTOR = 0.002
# Images per modality in a batch; the batch holds IMS_PER_BATCH x 3 images
_C.SOLVER.IMS_PER_BATCH = 64
# Weight lambda of the TGVA loss in the total objective (Sec. 3.4)
_C.SOLVER.TGVA_WEIGHT = 5.0
_C.SOLVER.SEED = 1234
# Full training-state checkpoint to resume from. Empty keeps the original
# fresh-training behavior.
_C.SOLVER.RESUME = ''
_C.SOLVER.CHECKPOINT_PERIOD = 60
_C.SOLVER.LOG_PERIOD = 50
_C.SOLVER.EVAL_PERIOD = 10

# -----------------------------------------------------------------------------
# TEST
# -----------------------------------------------------------------------------
_C.TEST = CN()
_C.TEST.IMS_PER_BATCH = 1024
# Checkpoint evaluated by test.py
_C.TEST.WEIGHT = ''

_C.OUTPUT_DIR = './logs'
