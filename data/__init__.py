"""Fixed dataset membership loading without implicit random repartitioning."""
from .partitions import FixedPartitions, load_fixed_partitions

__all__ = ["FixedPartitions", "load_fixed_partitions"]
