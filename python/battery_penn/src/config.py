from pathlib import Path

# Module and repository roots used to locate data, models, and outputs.
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parent

DATA_DIR = REPOSITORY_ROOT / "data"
PUBLIC_DATA_DIR = DATA_DIR / "public_dataset_10k" / "battery"
TRAIN_SHORT_DIR = PUBLIC_DATA_DIR / "train"
TRAIN_LONG_DIR = PUBLIC_DATA_DIR / "train"
TEST_FULL_DIR = PUBLIC_DATA_DIR / "test"
TEST_FINAL_DIR = PUBLIC_DATA_DIR / "test"
# Compatibility aliases used by the original final-stage entry points.
TRAIN_DATA_DIR = TRAIN_LONG_DIR
TEST_DATA_DIR = TEST_FINAL_DIR
BASELINE_MODEL_DIR = DATA_DIR / "models"

OUTPUT_DIR = PACKAGE_ROOT / "outputs"
MODEL_OUTPUT_DIR = OUTPUT_DIR / "models"
LOG_OUTPUT_DIR = OUTPUT_DIR / "logs"
COMPARISON_OUTPUT_DIR = OUTPUT_DIR / "comparison"

# Optional Keras model from the original final run, used as a baseline.
BASELINE_MODEL_PATH = BASELINE_MODEL_DIR / "all_physics_informed_battery_model_sequential12.keras"

# Stable feature order used by training and inference; simulation.py uses indices.
FEATURE_COLUMNS = [
    "PackCurrent",
    "PackVoltage",
    "PackT",
    "PackSOC",
    "PackInlet",
    "PackOutlet",
    "PumpFlow",
    "VehicleSpeed",
    "Tamb",
]

# Seven physical parameters returned by the neural network.
PARAMETER_COLUMNS = ["Rom", "Rp", "Cp", "ocv_bias", "h", "hca", "Rc"]

# Raw CSV signal names mapped to the standardized schema.
RAW_COLUMN_MAPPING = {
    "SubCANR_HvBattActCur": "PackCurrent",
    "TmRteIn_HvBattActPackU": "PackVoltage",
    "sTmSigIn_Te_HvBattCellTMax": "PackTmax",
    "sTmSigIn_Te_HvBattCellTMin": "PackTmin",
    "TmRteOut_HvBattInletCooltT": "PackInlet",
    "TmRteOut_HvBattOutletCooltT": "PackOutlet",
    "hvbattcellmaxsoc": "PackSOCmax",
    "hvbattcellminsoc": "PackSOCmin",
    "Pump_Heat_ActFlow": "PumpFlow",
    "COMM_VehicleSpd": "VehicleSpeed",
    "TmRteOut_AmbTEstimd": "Tamb",
}
