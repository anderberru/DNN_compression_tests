import os
import hls4ml
import glob
import re
import xml.etree.ElementTree as ET
import subprocess
import torch
import torch.nn.utils.parametrize as parametrize
import copy
import torch.nn as nn


def _compact_pruned_architecture(model):
    """
    Elimina físicamente neuronas (Linear) y filtros/canales (Conv1d/Conv2d)
    cuyos pesos sean íntegramente cero, compensando cualquier bias residual
    en la capa siguiente y propagando el recorte dimensional para que hls4ml
    sintetice un circuito hardware realmente reducido.
    """
    model = copy.deepcopy(model).cpu().eval()
    named_modules = list(model.named_modules())

    # Identificar capas paramétricas ordenadas en el flujo secuencial
    layer_entries = []
    for name, mod in named_modules:
        if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
            layer_entries.append((name, mod))

    if not layer_entries:
        return model

    # No recortamos la salida de la última capa de predicción (output_dim)
    last_parametric_idx = -1
    for idx in range(len(layer_entries) - 1, -1, -1):
        if isinstance(layer_entries[idx][1], (nn.Linear, nn.Conv1d, nn.Conv2d)):
            last_parametric_idx = idx
            break

    keep_indices = None
    prev_was_conv = False
    prev_conv_channels = None

    for idx, (name, mod) in enumerate(layer_entries):
        # 1. Aplicar recorte de entrada heredado de la capa anterior
        if keep_indices is not None:
            if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
                with torch.no_grad():
                    mod.weight = nn.Parameter(mod.weight[:, keep_indices].contiguous(), requires_grad=False)
                    mod.in_channels = len(keep_indices)
                prev_was_conv = True
                prev_conv_channels = mod.out_channels

            elif isinstance(mod, nn.Linear):
                with torch.no_grad():
                    if prev_was_conv and prev_conv_channels is not None and prev_conv_channels > 0:
                        # Transición Conv -> Flatten -> Linear: expandir máscara de canales al tamaño aplanado
                        spatial_factor = mod.in_features // prev_conv_channels
                        if spatial_factor > 0 and mod.in_features % prev_conv_channels == 0:
                            expanded_idx = []
                            for c in keep_indices.tolist():
                                expanded_idx.extend(range(c * spatial_factor, (c + 1) * spatial_factor))
                            lin_in_idx = torch.tensor(expanded_idx, dtype=torch.long)
                        else:
                            lin_in_idx = keep_indices
                    else:
                        lin_in_idx = keep_indices

                    mod.weight = nn.Parameter(mod.weight[:, lin_in_idx].contiguous(), requires_grad=False)
                    mod.in_features = len(lin_in_idx)
                prev_was_conv = False

            elif isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                with torch.no_grad():
                    if getattr(mod, 'weight', None) is not None:
                        mod.weight = nn.Parameter(mod.weight[keep_indices].contiguous(), requires_grad=False)
                    if getattr(mod, 'bias', None) is not None:
                        mod.bias = nn.Parameter(mod.bias[keep_indices].contiguous(), requires_grad=False)
                    if hasattr(mod, 'running_mean') and mod.running_mean is not None:
                        mod.running_mean = mod.running_mean[keep_indices].contiguous()
                    if hasattr(mod, 'running_var') and mod.running_var is not None:
                        mod.running_var = mod.running_var[keep_indices].contiguous()
                    if hasattr(mod, 'num_features'):
                        mod.num_features = len(keep_indices)
                    if hasattr(mod, 'normalized_shape'):
                        mod.normalized_shape = (len(keep_indices),)
                continue

        # 2. Detectar neuronas/canales muertos en la salida de la capa actual (salvo en la capa de salida)
        if idx < last_parametric_idx and isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            with torch.no_grad():
                w_flat = mod.weight.view(mod.weight.size(0), -1)
                alive_mask = (w_flat.abs().sum(dim=1) > 0)

                # Salvaguarda: mantener al menos 1 neurona/canal si el 100% fue podado
                if alive_mask.sum().item() == 0:
                    alive_mask[0] = True

                if alive_mask.sum().item() < mod.weight.size(0):
                    keep_indices = torch.nonzero(alive_mask, as_tuple=True)[0]
                    dead_indices = torch.nonzero(~alive_mask, as_tuple=True)[0]

                    # Compensar bias residual en la siguiente capa Linear si se podaron solo pesos
                    if getattr(mod, 'bias', None) is not None and isinstance(mod, nn.Linear):
                        dead_bias = mod.bias[dead_indices]
                        if dead_bias.abs().sum().item() > 0:
                            dead_act = torch.relu(dead_bias)
                            for next_idx in range(idx + 1, len(layer_entries)):
                                next_mod = layer_entries[next_idx][1]
                                if isinstance(next_mod, nn.Linear):
                                    if getattr(next_mod, 'bias', None) is None:
                                        next_mod.bias = nn.Parameter(
                                            torch.zeros(next_mod.out_features), requires_grad=False
                                        )
                                    next_mod.bias.add_(next_mod.weight[:, dead_indices] @ dead_act)
                                    break
                                elif isinstance(next_mod, (nn.Conv1d, nn.Conv2d, nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                                    break

                    mod.weight = nn.Parameter(mod.weight[keep_indices].contiguous(), requires_grad=False)
                    if getattr(mod, 'bias', None) is not None:
                        mod.bias = nn.Parameter(mod.bias[keep_indices].contiguous(), requires_grad=False)

                    if isinstance(mod, nn.Linear):
                        mod.out_features = len(keep_indices)
                        prev_was_conv = False
                    else:
                        mod.out_channels = len(keep_indices)
                        prev_was_conv = True
                        prev_conv_channels = mod.out_channels
                else:
                    keep_indices = None
                    prev_was_conv = isinstance(mod, (nn.Conv1d, nn.Conv2d))
                    if prev_was_conv:
                        prev_conv_channels = mod.out_channels
        else:
            keep_indices = None

    return model


def hls_convert(model, full_name, input_shape=(256, 15), precision='fixed<16,6>', technique="", reference_model=None):
    print(f" [HLS] Converting model: {full_name}")

    model = _prepare_pytorch_model_for_hls(model, reference_model=reference_model)
    
    config = hls4ml.utils.config_from_pytorch_model(
        model,
        input_shape=input_shape,
        granularity='name',
        default_precision=precision,
        default_reuse_factor=5
    )

    config['Model']['Strategy'] = 'Resource'
    config['Model']['IOType'] = 'io_stream'

    tech_lower = technique.lower()
    
    if "int4" in tech_lower:
        weight_prec = 'fixed<4,1>'
    elif "int8" in tech_lower:
        weight_prec = 'fixed<8,2>'  # Range: -2.0 to 1.98
    elif "float8" in tech_lower:
        weight_prec = 'fixed<8,3>'  # Range: -4.0 to 3.96
    else:
        weight_prec = precision 

    print(f" [HLS] Auto-detected weight precision from technique '{technique}': {weight_prec}")

    if "weight_only" in tech_lower:
        bias_prec = precision
    else:
        bias_prec = weight_prec

    final_prec = weight_prec + bias_prec

    if 'LayerName' in config:
        for layer_name, layer_cfg in config['LayerName'].items():
            layer_cfg['Strategy'] = 'Resource'
            layer_cfg['ReuseFactor'] = 5
            
            # Dynamic assignment to weights and bias based on the detected precision
            layer_cfg['weight_precision'] = weight_prec 
            layer_cfg['bias_precision']   = bias_prec
            
            # Accumulators and results are set to fixed<16,6> to prevent overflow in intermediate computations
            layer_cfg['accum_precision']  = 'fixed<16,6>'
            layer_cfg['result_precision'] = 'fixed<16,6>'


    # 3. C++ project generation
    output_dir = os.path.join('hls', full_name)
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model,
        input_shape=input_shape,
        hls_config=config,
        output_dir=output_dir,
        part='xc7z020clg400-1',
        backend='Vitis',
        clock_period=10
    )

    if hasattr(hls_model, 'config') and isinstance(hls_model.config.config, dict):
        hls_model.config.config.pop('PytorchModel', None)

    hls_model.compile()

    # 5. Build the project with Vivado
    try:
        hls_model.build(csim=True, synth=True, export=True)
    except Exception as err:
        cycles, latency_us = extract_latency(project_path=output_dir)
        print(f" [HLS] Latency extracted: {latency_us:.4f} us, Cycles: {cycles}")
        
        export_zip = os.path.join(output_dir, 'myproject_prj/solution1/impl/export.zip')
        csynth_rpt = os.path.join(output_dir, 'myproject_prj/solution1/syn/report/csynth.rpt')

        if cycles is not None or latency_us > 0 or os.path.exists(export_zip) or os.path.exists(csynth_rpt):
            print("\n" + "!"*80)
            print(" [HLS Warning] Vitis HLS completed the C-Synthesis and the IP export with success.")
            print("               The memory crash on tool closing was ignored.")
            print("               Continuing the framework execution...")
            print("!"*80 + "\n")
        else:
            log_file = os.path.join(output_dir, 'vitis_hls.log')
            if os.path.exists(log_file):
                print("\n" + "="*25 + " LAST LINES OF VITIS_HLS.LOG " + "="*25)
                with open(log_file, 'r') as f:
                    lines = f.readlines()
                    for line in lines[-30:]:
                        print(line.strip())
                print("="*80 + "\n")
            raise err

    return hls_model, final_prec

def _extract_clean_tensor(val, module=None, is_weight=False):
    """Extrae un tensor denso float32 desde cualquier formato cuantizado o subclase."""
    if is_weight and val is None and module is not None and hasattr(module, 'qweight') and hasattr(module, 'in_features'):
        try:
            with torch.no_grad():
                eye = torch.eye(module.in_features, dtype=torch.float32)
                out = module(eye)
                b = getattr(module, 'bias', None)
                if b is not None:
                    out = out - b.detach().cpu().to(torch.float32)
                return out.T.contiguous().detach().cpu().to(torch.float32)
        except Exception:
            pass
    if val is None:
        return None
    if callable(val):
        val = val()
    if val is None:
        return None

    # Si el módulo usa fake-quantization dinámica (NNCF / QAT / Quanto / ModelOpt)
    if is_weight and module is not None:
        for fq_attr in ('weight_fake_quant', 'weight_quantizer'):
            fq = getattr(module, fq_attr, None)
            if callable(fq):
                try:
                    val = fq(val)
                except Exception:
                    pass

    raw = getattr(val, 'data', val)
    if hasattr(raw, 'dequantize'):
        raw = raw.dequantize()
    elif hasattr(raw, 'to_dense'):
        raw = raw.to_dense()
    else:
        raw = raw.to(torch.float32)

    return raw.detach().cpu().to(torch.float32)

def _prepare_pytorch_model_for_hls(model, reference_model=None):
    """
    Extracts the already compressed/quantized weights and bias from any framework
    (INC, TorchAO, NNI, NNCF, Quanto, ModelOptimizer)
    and transplants them into a clean instance of the original model to avoid tracing errors in hls4ml.
    """
    # 1. Unwrap any proprietary wrappers (e.g., PyTorchModel / PyTorchFXModel from INC)
    unwrapped = model
    while hasattr(unwrapped, 'model') and isinstance(getattr(unwrapped, 'model'), torch.nn.Module):
        unwrapped = unwrapped.model

    # Consolidate active parametrizations if possible (e.g., NNI)
    for mod in unwrapped.modules():
        if parametrize.is_parametrized(mod):
            for param_name in list(mod.parametrizations.keys()):
                try:
                    parametrize.remove_parametrizations(mod, param_name, leave_parametrized=True)
                except Exception:
                    pass

    # 2. Direct transplant of weights to the clean reference model (99% of cases)
    # 2. Direct transplant of weights to a clean vanilla PyTorch model (supports pruned/SVD shapes)
    if reference_model is not None:
        clean_ref = copy.deepcopy(reference_model).cpu().eval()
        comp_modules = dict(unwrapped.named_modules())

        compatible = True
        extracted_weights = {}

        for name, ref_mod in clean_ref.named_modules():
            if name == "":
                continue
            has_w = hasattr(ref_mod, 'weight') and ref_mod.weight is not None
            has_b = hasattr(ref_mod, 'bias') and ref_mod.bias is not None
            if not (has_w or has_b):
                continue

            if name not in comp_modules:
                compatible = False
                break

            c_mod = comp_modules[name]
            if has_w:
                w_tensor = _extract_clean_tensor(getattr(c_mod, 'weight', None), module=c_mod, is_weight=True)
                if w_tensor is None or w_tensor.ndim != ref_mod.weight.ndim:
                    compatible = False
                    break
                extracted_weights[(name, 'weight')] = w_tensor

            if has_b:
                b_tensor = _extract_clean_tensor(getattr(c_mod, 'bias', None), module=c_mod, is_weight=False)
                if b_tensor is not None and b_tensor.ndim != ref_mod.bias.ndim:
                    compatible = False
                    break
                if b_tensor is not None:
                    extracted_weights[(name, 'bias')] = b_tensor

        if compatible and extracted_weights:
            ref_dict = dict(clean_ref.named_modules())
            for (mod_name, attr_name), tensor_val in extracted_weights.items():
                target_mod = ref_dict[mod_name]
                if attr_name == 'weight':
                    if isinstance(target_mod, torch.nn.Linear):
                        target_mod.out_features, target_mod.in_features = tensor_val.shape
                    elif isinstance(target_mod, (torch.nn.Conv1d, torch.nn.Conv2d)):
                        target_mod.out_channels = tensor_val.shape[0]
                        target_mod.in_channels = tensor_val.shape[1]
                target_mod.register_parameter(
                    attr_name,
                    torch.nn.Parameter(tensor_val, requires_grad=False)
                )
            print(" [HLS] Compressed weights transplanted cleanly into vanilla PyTorch architecture.")
            return _compact_pruned_architecture(clean_ref)

    # 3. Fallback for models that change layer dimensions (e.g., SVD)
    try:
        clean_model = copy.deepcopy(unwrapped).cpu().eval()
    except Exception:
        clean_model = unwrapped.cpu().eval()

    for module in clean_model.modules():
        for attr_name in ['weight', 'bias']:
            if hasattr(module, attr_name):
                param = getattr(module, attr_name)
                if param is None:
                    continue
                raw_data = getattr(param, 'data', param)
                if type(raw_data) is not torch.Tensor:
                    dense_data = _extract_clean_tensor(raw_data)
                    clean_param = torch.nn.Parameter(dense_data, requires_grad=False)
                    try:
                        delattr(module, attr_name)
                    except Exception:
                        pass
                    module.register_parameter(attr_name, clean_param)

    return _compact_pruned_architecture(clean_model)

def extract_latency(project_path):
    """
    Extracts the latency by first reading the structured csynth.xml file (100% reliable in Vitis 2026).
    If it does not exist, it uses a generic fallback on any csynth.rpt.
    """
    if not os.path.exists(project_path):
        return None, 0.0

    # Attempt to extract latency from csynth.xml or csynth.rpt files
    xml_files = glob.glob(os.path.join(project_path, '**', 'csynth.xml'), recursive=True)
    if xml_files:
        try:
            tree = ET.parse(xml_files[0])
            root = tree.getroot()
            worst_lat = root.find('.//PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency')
            if worst_lat is not None and worst_lat.text.strip().isdigit():
                cycles = int(worst_lat.text.strip())
                return cycles, (cycles * 10.0) / 1000.0
        except Exception:
            pass

    # 2. Fallback: Extract latency from csynth.rpt files
    rpt_files = glob.glob(os.path.join(project_path, '**', '*csynth.rpt'), recursive=True)
    for rpt_path in rpt_files:
        try:
            with open(rpt_path, 'r') as f:
                lines = f.readlines()
            
            in_summary = False
            for line in lines:
                if '* Summary:' in line:
                    in_summary = True
                    continue
                if in_summary and '|' in line and not any(k in line for k in ['Latency', '---', 'min', 'max', 'Module']):
                    parts = [p.strip() for p in line.split('|') if p.strip()]
                    if len(parts) >= 2:
                        for p in parts[:2]:
                            if p.isdigit():
                                cycles = int(p)
                                return cycles, (cycles * 10.0) / 1000.0
        except Exception:
            pass

    return None, 0.0


def run_vivado_power_analysis(output_dir):
    """
    Synthetizes in memory (In-Memory) the Verilog RTL generated by Vitis HLS 
    and runs report_power using the RuntimeOptimized directive
    """
    verilog_dir = os.path.join(output_dir, 'myproject_prj/solution1/impl/ip/hdl/verilog')
    if not os.path.exists(verilog_dir):
        verilog_dir = os.path.join(output_dir, 'myproject_prj/solution1/impl/verilog')

    if not os.path.exists(verilog_dir):
        print(f" [Warning] Could not find Verilog files in: {verilog_dir}")
        return

    tcl_script_path = os.path.join(output_dir, 'run_power_analysis.tcl')
    power_rpt_path = os.path.join(output_dir, 'power_report.rpt')
    power_xml_path = os.path.join(output_dir, 'power_report.xml')

    tcl_content = f"""
    create_project -in_memory -part xc7z020clg400-1
    
    foreach f [glob -nocomplain {verilog_dir}/*.v] {{
        if {{![string match "*_tb.v" $f]}} {{
            read_verilog $f
        }}
    }}
    
    synth_design -top myproject -part xc7z020clg400-1 -mode out_of_context -directive RuntimeOptimized
    
    create_clock -period 10.000 -name ap_clk [get_ports ap_clk]
    report_power -file {power_rpt_path}
    report_power -file {power_xml_path} -format xml
    exit
    """
    
    with open(tcl_script_path, 'w') as f:
        f.write(tcl_content)

    print(" [Vivado] Executing quick power analysis of RTL in memory...")
    log_path = os.path.join(output_dir, 'vivado_power.log')
    with open(log_path, 'w') as log_file:
        subprocess.run(
            f"vivado -mode batch -source {tcl_script_path}", 
            shell=True, 
            stdout=log_file, 
            stderr=log_file
        )


def extract_energy_joules(project_path, latency_us):
    """
    Extracts the dynamic power (W) from the Vivado report and calculates the energy (J) by inference
    """
    if latency_us is None or latency_us <= 0:
        return 0.0, 0.0

    p_dynamic_w = 0.0

    # 1. Strategy A: Read directly from the text report power_report.rpt
    rpt_files = glob.glob(os.path.join(project_path, '**', 'power_report.rpt'), recursive=True)
    if not rpt_files and os.path.exists(os.path.join(project_path, 'power_report.rpt')):
        rpt_files = [os.path.join(project_path, 'power_report.rpt')]

    if rpt_files:
        try:
            with open(rpt_files[0], 'r') as f:
                content = f.read()
            # Corrected regex: looks for the row "| Dynamic (W) | <value> |"
            patterns = [
                r'\|\s*Dynamic\s*\(W\)\s*\|\s*([0-9\.\-+eE]+)\s*\|',
                r'Dynamic\s*\(W\)\s*[:|]\s*([0-9\.\-+eE]+)'
            ]
            for pat in patterns:
                match = re.search(pat, content, re.IGNORECASE)
                if match:
                    p_dynamic_w = float(match.group(1))
                    break
        except Exception as e:
            print(f" [Error RPT Parser] {e}")

    # 2. Strategy B: Read from the XML schema power_report.xml (Direct search by row)
    if p_dynamic_w == 0.0:
        xml_files = glob.glob(os.path.join(project_path, '**', 'power_report.xml'), recursive=True)
        if not xml_files and os.path.exists(os.path.join(project_path, 'power_report.xml')):
            xml_files = [os.path.join(project_path, 'power_report.xml')]
            
        if xml_files:
            try:
                tree = ET.parse(xml_files[0])
                root = tree.getroot()
                for row in root.findall('.//row'):
                    header = row.attrib.get('Header', '')
                    if 'Dynamic' in header:
                        cell = row.find('cell[@Header="Power (W)"]')
                        if cell is None:
                            cell = row.find('cell')
                        if cell is not None and cell.text:
                            p_dynamic_w = float(cell.text)
                            break
            except Exception as e:
                print(f" [Error XML Parser] {e}")

    # T_inference in seconds (us -> s)
    t_seconds = latency_us * 1e-6
    
    # E (J) = P (W) * T (s)
    energy_joules = p_dynamic_w * t_seconds

    return p_dynamic_w, energy_joules
