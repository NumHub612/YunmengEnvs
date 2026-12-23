# -*- encoding: utf-8 -*-
"""
Copyright (C) 2024, The YunmengEnvs Project Contributors. Welcome aboard YunmengEnvs!

YunmengEnvs command-line entry point.
"""

import argparse
import datetime

import yunmeng as ym
from yunmeng.setting import logger, print_logo
from yunmeng.workflow import Orchestrator, Workflow


class YunmengEnvsApp:
    """Yunmeng entry point."""

    def __init__(self):
        self._parser = argparse.ArgumentParser(description="YunmengEnvs")
        self._parser.add_argument("config", type=str, help="config yaml")
        self._parser.add_argument("--seed", type=int, help="random seed")
        self._workflow = None
        self._result = None

    @property
    def workflow(self) -> Workflow:
        """Return the task workflow."""
        return self._workflow

    @property
    def result(self):
        """Return workflow result."""
        return self._result

    def prologue(self):
        """Read configuration and create a Workflow."""
        year = datetime.datetime.now().year
        version = ym.__version__
        print_logo(version, year)
        try:
            args = self._parser.parse_args()
            orchestrator = Orchestrator(args)
            self._workflow = Workflow(orchestrator, seed=args.seed)
        except Exception as error:
            logger.exception(error)
            raise

    def run(self):
        """Execute the task."""
        try:
            self._result = self._workflow.run()
        except Exception as error:
            logger.exception(error)
            raise

    def epilogue(self):
        """Exit the task."""
        print("\nYunmengEnvs completed. Thanks for supporting, enjoy your journey!")


if __name__ == "__main__":
    app = YunmengEnvsApp()
    logger.info("--------- YunmengEnvs starting ---------")
    app.prologue()
    app.run()
    app.epilogue()
    logger.info("--------- YunmengEnvs finished ---------")
