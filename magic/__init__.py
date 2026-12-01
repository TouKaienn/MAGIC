"""MAGIC: multi-resolution feature-grid INR with a cross-level neural entropy model
and active coordinate sampling, for compressing 3D scalar volumes."""
from .model import MultiResFeatureGrid
from .entropy_model import MultiResLevelContextEntropyModel
from .ac_codec import encode_multires_level_ac, decode_multires_level_ac
from .sampling import ActiveVoxelSampler, flat_indices_to_coords
from .utils import load_volume, make_coord_grid

__all__ = ["MultiResFeatureGrid", "MultiResLevelContextEntropyModel",
           "encode_multires_level_ac", "decode_multires_level_ac",
           "ActiveVoxelSampler", "flat_indices_to_coords", "load_volume", "make_coord_grid"]
