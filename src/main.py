"""Entry point: ``python src/main.py -c config/config_shiba.yaml fit``."""

from lightning.pytorch.cli import LightningArgumentParser, LightningCLI


class MyLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser: LightningArgumentParser) -> None:
        # the LR scheduler milestones are fractions of the number of epochs
        parser.link_arguments("trainer.max_epochs", "model.init_args.max_epochs", apply_on="parse")
        # the model needs to know which time indices the data module provides
        parser.link_arguments("data.init_args.listTimesIdx", "model.init_args.listTimesIdx", apply_on="parse")
        parser.link_arguments("data.init_args.target_indices", "model.init_args.target_indices", apply_on="parse")


def cli_main() -> None:
    MyLightningCLI(
        save_config_kwargs={"overwrite": True},
        parser_kwargs={"parser_mode": "omegaconf"},
    )


if __name__ == "__main__":
    cli_main()
