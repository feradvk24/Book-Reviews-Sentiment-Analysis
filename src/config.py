from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


RANDOM_STATE = 42

NEGATION_WORDS = {"no", "not", "nor", "never", "neither", "none", "nothing", "cannot", "without"}
STOP_WORDS = ENGLISH_STOP_WORDS - NEGATION_WORDS
