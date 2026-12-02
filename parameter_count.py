"""Public compatibility entry point for registered model parameter statistics."""
from .inspection.parameters import count_parameters, parameter_statistics
from .inspection.cli import main

__all__ = ["count_parameters", "parameter_statistics", "main"]

if __name__ == "__main__":
    main()
