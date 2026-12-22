"""Mars terrain segmentation on NASA/JPL's AI4Mars dataset."""

CLASSES = ("soil", "bedrock", "sand", "big_rock")
NUM_CLASSES = len(CLASSES)
IGNORE_INDEX = 255
HAZARDS = (2, 3)  # sand (getting stuck) and big rock (collision)
