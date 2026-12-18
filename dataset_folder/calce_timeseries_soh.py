import pickle
from pathlib import Path
import numpy as np
import torch
import joblib
from sklearn.preprocessing import StandardScaler


def get_val(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def create_dataset_lstm_soh(
    cells, 
    fixed_length=256,  # Sequence length (seq_len) per cycle for the LSTM
    mode='relative', 
    as_percentage=False
):
    X, y, cell_ids = [], [], []
    
    for cell_idx, cell in enumerate(cells):
        cell_identifier = get_val(cell, 'cell_id', f"Cell_{cell_idx}")
        cycle_data = get_val(cell, 'cycle_data', [])
        
        cycle_sequences = []
        discharge_capacities = []
        
        for cycle in cycle_data:
            def get_clean_array(obj, attr_name):
                val = get_val(obj, attr_name, [])
                if val is None:
                    return np.array([])
                if not isinstance(val, (list, tuple, np.ndarray)):
                    val = [val]
                clean_val = [x for x in val if x is not None]
                return np.array(clean_val, dtype=float)
            
            v = get_clean_array(cycle, 'voltage_in_V')
            c = get_clean_array(cycle, 'current_in_A')
            t = get_clean_array(cycle, 'time_in_s')
            
            # Shape: (fixed_length, 3 features) -> matches PyTorch LSTM (seq_len, input_size)
            cycle_seq = np.zeros((fixed_length, 3))
            
            if len(v) > 1 and len(c) > 1 and len(t) > 1:
                idx_new = np.linspace(0, 1, fixed_length)
                
                v_resampled = np.interp(idx_new, np.linspace(0, 1, len(v)), v)
                c_resampled = np.interp(idx_new, np.linspace(0, 1, len(c)), c)
                t_resampled = np.interp(idx_new, np.linspace(0, 1, len(t)), t - t[0])
                
                cycle_seq[:, 0] = v_resampled
                cycle_seq[:, 1] = c_resampled
                cycle_seq[:, 2] = t_resampled
                
            cycle_sequences.append(cycle_seq)
            
            cap = get_val(cycle, 'discharge_capacity_in_Ah', 0.0)
            if isinstance(cap, (list, np.ndarray, torch.Tensor)):
                cap = float(np.max(cap)) if len(cap) > 0 else 0.0
            else:
                cap = float(cap) if cap is not None else 0.0
            discharge_capacities.append(cap)
            
        total_cycles = len(cycle_sequences)
        if total_cycles == 0:
            continue
            
        if mode == 'relative':
            nominal_cap = get_val(cell, 'nominal_capacity_in_Ah', None)
            if nominal_cap is not None:
                nominal_capacity = float(nominal_cap)
            else:
                nominal_capacity = discharge_capacities[0] if discharge_capacities[0] > 0 else 1.0

        for i in range(total_cycles):
            X.append(cycle_sequences[i])
            
            Qd = discharge_capacities[i]
            if mode == 'relative':
                soh = Qd / nominal_capacity
                if as_percentage:
                    soh *= 100.0
            else:
                soh = Qd 
                
            y.append(float(soh))
            cell_ids.append(cell_identifier)
            
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), np.array(cell_ids)


CALCE_FILES = [
    "calce_processed/CALCE_CS2_33.pkl",
    "calce_processed/CALCE_CS2_34.pkl",
    "calce_processed/CALCE_CS2_35.pkl",
    "calce_processed/CALCE_CS2_36.pkl",
    "calce_processed/CALCE_CS2_37.pkl",
    "calce_processed/CALCE_CS2_38.pkl",
    "calce_processed/CALCE_CX2_16.pkl",
    "calce_processed/CALCE_CX2_33.pkl",
    "calce_processed/CALCE_CX2_34.pkl",
    "calce_processed/CALCE_CX2_35.pkl",
    "calce_processed/CALCE_CX2_36.pkl",
    "calce_processed/CALCE_CX2_37.pkl",
    "calce_processed/CALCE_CX2_38.pkl",
]


def load_dataset(
    split: str = "test", 
    fixed_length: int = 64
):
    from dataset_folder.myDataset import MyDataset

    class PreSequencedDataset(MyDataset):
        @property
        def sequence_length(self):
            return None

        @sequence_length.setter
        def sequence_length(self, value):
            pass

    project_root = Path(__file__).resolve().parent.parent

    test_ids = [
        'RWTH_015', 'UL-PUR_N15-OV3_18650_NCA_23C_0-100_0.5-0.5C_c',
        'HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_j', 'RWTH_048',
        'HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_n', 'CALCE_CX2_16',
        'RWTH_010', 'RWTH_005', 'HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_l',
        'RWTH_018', 'RWTH_029', 'RWTH_032', 'CALCE_CX2_35', 'RWTH_043',
        'RWTH_014', 'HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_f', 'RWTH_007',
        'CALCE_CX2_38', 'RWTH_046', 'RWTH_011',
        'HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_e', 'RWTH_039', 'RWTH_002',
        'RWTH_049', 'RWTH_020', 'RWTH_036', 'RWTH_013', 'RWTH_026',
        'RWTH_037', 'RWTH_040', 'RWTH_008', 'CALCE_CS2_38', 'RWTH_028',
        'RWTH_024'
    ]
    
    train_cells = []
    test_cells = []
    for rel_path in CALCE_FILES:
        file_path = project_root / rel_path
        if file_path.exists():
            is_test = any(test_id in str(file_path) for test_id in test_ids)

            with file_path.open("rb") as f:
                data = pickle.load(f)
                if isinstance(data, list):
                    (test_cells if is_test else train_cells).extend(data)
                else:
                    (test_cells if is_test else train_cells).append(data)

    if split == "train":
        selected_cells = train_cells
    elif split == "test":
        selected_cells = test_cells
    else:
        selected_cells = train_cells + test_cells

    X, y, _ = create_dataset_lstm_soh(
        selected_cells, 
        fixed_length=fixed_length
    )

    if len(X) > 0:
        N, seq_len, n_features = X.shape
        X_2d = X.reshape(-1, n_features)
        
        scaler = joblib.load('dataset_folder/scaler_lstm.joblib')
        X_scaled = scaler.transform(X_2d)
        
        X = X_scaled.reshape(N, seq_len, n_features).astype(np.float32)

    y = y.reshape(-1, 1).astype(np.float32)

    dataset = PreSequencedDataset(features=X, labels=y, split="all")
    dataset.split = "test"
    return dataset
