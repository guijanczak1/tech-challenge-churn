import random
import logging
import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    logger.info("Seeds fixadas: %d", seed)