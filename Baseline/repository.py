"""Imports for the 3D locator and active experiment in this checkout."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCATOR = ROOT / "Phase1_Single_Source_Single_Intensity/tools/rind3d_locator"
PHASE4 = ROOT / "Phase4_Multi_Source_3D"

# These existing entry points use flat imports, including their own scene and train modules.
sys.path[:0] = [str(LOCATOR), str(LOCATOR / "budget")]
