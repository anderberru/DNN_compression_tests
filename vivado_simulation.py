import numpy as np
import pandas as pd
from hls_convert import hls_convert, extract_latency, run_vivado_power_analysis, extract_energy_joules
# import tensorflow as tf
# from tensorflow.keras import layers, models
import os
import shutil

def simulate_vivado(model_cache, grid_results, dataset_cache, input_shape_cache, original_model_cache=None):
    grid_vivado = []
    for i in range(len(grid_results)):
        model_name = grid_results[i]["model"]
        framework = grid_results[i]["framework"]
        technique = grid_results[i]["technique"]
        rmse_original = grid_results[i]["original_rmse"]
        latency_original = grid_results[i]["original_latency_ms"]
        energy_original = grid_results[i]["original_energy_consumption_J"]
        
        full_name = f"{model_name}-{framework}-{technique}"
        full_name = full_name.replace("->", "_")
        hls_project_dir = 'hls/' + full_name
        quant_precision = 'fixed<16,6>'

        technique = grid_results[i]["technique"]

        pt_model = model_cache[i]
        ref_model = original_model_cache.get(model_name) if original_model_cache else None
        dataset = dataset_cache[model_name]
        input_shape = input_shape_cache[i]

        try:
            # convert the model to HLS and compile it to simulate it with Vivado
            hls_model, final_precision = hls_convert(model=pt_model, full_name=full_name, input_shape=input_shape, precision=quant_precision, technique=technique, reference_model=ref_model)

            x_test = dataset.features
            y_test = dataset.labels

            if hasattr(x_test, 'detach'):
                x_test_np = x_test.detach().cpu().numpy()
            elif isinstance(x_test, (pd.DataFrame, pd.Series)):
                x_test_np = x_test.values
            else:
                x_test_np = np.array(x_test)


            X_test_np = np.ascontiguousarray(x_test_np, dtype=np.float32)

            y_pred_hls = hls_model.predict(X_test_np)

            if hasattr(y_test, 'detach'):
                y_true = y_test.detach().cpu().numpy().ravel()
            elif isinstance(y_test, (pd.DataFrame, pd.Series)):
                y_true = y_test.values.ravel()
            else:
                y_true = np.array(y_test).ravel()

            y_pred = np.array(y_pred_hls).ravel()

            rmse_test = np.sqrt(np.mean((y_true - y_pred) ** 2))

            _, latency_us = extract_latency(project_path=hls_project_dir)
            # print(f"Latency: {latency_us:.2f} us")
            latency_ms = latency_us * 0.001
            # print(f"Latency: {latency_ms:.4f} ms")
            rmse_increase = rmse_test - rmse_original
            speedup_factor = latency_original / latency_ms

            run_vivado_power_analysis(output_dir=hls_project_dir)
            p_dynamic_w, energy_joules = extract_energy_joules(project_path=hls_project_dir, latency_us=latency_us)
            # p_dynamic_w, energy_joules = 0.0, 0.0
            print(f"Dynamic Power: {p_dynamic_w:.4f} W, Energy: {energy_joules:.6f} J")

            grid_vivado.append(
                {
                    "model": model_name,
                    "framework": framework,
                    "technique": technique,
                    "quant_precision": final_precision,
                    "original_rmse": rmse_original,
                    "compressed_rmse": rmse_test,
                    "rmse_increase": rmse_increase,
                    "original_latency_ms": latency_original,
                    "compressed_latency_ms": latency_ms,
                    "speedup_factor": speedup_factor,
                    "original_energy_joules": energy_original,
                    "compressed_energy_joules": energy_joules,
                    "compressed_power_w": p_dynamic_w
                }
            )
        except Exception as e:
            print(f"\n [ERROR Vivado] Falló {full_name}: {e}\n")
            grid_vivado.append(
                {
                    "model": model_name,
                    "framework": framework,
                    "technique": technique,
                    "quant_precision": "ERROR",
                    "original_rmse": rmse_original,
                    "compressed_rmse": None,
                    "rmse_increase": None,
                    "original_latency_ms": latency_original,
                    "compressed_latency_ms": None,
                    "speedup_factor": None,
                    "original_energy_joules": energy_original,
                    "compressed_energy_joules": None,
                    "compressed_power_w": None,
                }
            )
        finally:
            if os.path.exists(hls_project_dir): # if you want to keep the HLS project, comment this block
                try:
                    shutil.rmtree(hls_project_dir, ignore_errors=True)
                    print(f" [Clean] HLS project deleted: {hls_project_dir}")
                except Exception as err:
                    print(f" [Warning] Could not delete {hls_project_dir}: {err}")

    return grid_vivado


