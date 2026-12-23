# -*- encoding: utf-8 -*-
"""
Project configurations.
"""

import logging
import sys

LOGO = r"""
 __   __                                                   
 \ \ / /  _   _   _ __    _ __ ___     ___   _ __     __ _ 
  \ V /  | | | | | '_ \  | '_ ` _ \   / _ \ | '_ \   / _` |
   | |   | |_| | | | | | | | | | | | |  __/ | | | | | (_| |   
   |_|    \__,_| |_| |_| |_| |_| |_|  \___| |_| |_|  \__, |
                                                     |___/ 
  _____          ><(((('>                                  
 | ____|  _ __   __   __  ___        ><(((('>                      
 |  _|   | '_ \  \ \ / / / __|                          ><(((('>         
 | |___  | | | |  \ V /  \__ \                           
 |_____| |_| |_|   \_/   |___/       -- v%s                                                                                                      
"""


def print_logo(version: str, year: int):
    print(LOGO % version)
    print(
        f"Copyright (C) {year}, The YunmengEnvs Project Contributors. Welcome aboard YunmengEnvs!"
    )
    print("https://github.com/NumHub612/YunmengEnvs\n")


# set up logging system
def _make_logger(
    log_id: str = "yunmeng", output_file: str = "yunmeng.log"
) -> logging.Logger:
    logger = logging.getLogger(log_id)
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S"
    )
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(formatter)
        logger.addHandler(h)

    if output_file:
        h = logging.FileHandler(output_file)
        h.setFormatter(formatter)
        logger.addHandler(h)

    logger.setLevel(logging.INFO)
    return logger


logger = _make_logger("yunmeng")


# set up random seed
class _Settings:
    """Global settings."""

    def __init__(self):
        self._store: dict = {"log_level": "INFO", "device": "cpu"}

    def load(self, configs: dict):
        """Load env settings from config file."""
        if not configs:
            return
        self._store.update(configs)
        level = str(self._store.get("log_level", "INFO")).upper()
        logger.setLevel(getattr(logging, level, logging.INFO))

    def get(self, key: str, default: object = None):
        return self._store.get(key, default)

    def __getitem__(self, key: str):
        return self._store[key]


settings = _Settings()
