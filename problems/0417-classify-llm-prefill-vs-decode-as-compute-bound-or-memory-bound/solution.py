def classify_llm_phases(
    num_params: int,
    sequence_length: int,
    batch_size: int,
    bytes_per_param: int,
    peak_flops: float,
    peak_bandwidth: float,
) -> dict:
    """
    Analyze prefill and decode phases of LLM inference using the Roofline Model.

    Args:
        num_params: Total number of model parameters
        sequence_length: Number of input tokens processed during prefill
        batch_size: Number of sequences processed in parallel during decode
        bytes_per_param: Memory footprint per parameter (e.g., 2 for FP16)
        peak_flops: Hardware peak compute throughput (FLOP/s)
        peak_bandwidth: Hardware peak memory bandwidth (bytes/s)

    Returns:
        Dictionary containing ridge_point and analysis dicts for 'prefill' and 'decode',
        each with total_flops, memory_bytes, arithmetic_intensity, bottleneck,
        achieved_flops, and utilization_percent.
    """
    ridge_point = peak_flops / peak_bandwidth
    memory_bytes = num_params * bytes_per_param

    def analyze_phase(num_tokens: int) -> dict:
        total_flops = 2 * num_params * num_tokens
        arithmetic_intensity = total_flops / memory_bytes

        if arithmetic_intensity >= ridge_point:
            bottleneck = "compute-bound"
            achieved_flops = peak_flops
        else:
            bottleneck = "memory-bound"
            achieved_flops = arithmetic_intensity * peak_bandwidth

        utilization_percent = (achieved_flops / peak_flops) * 100.0

        return {
            "total_flops": total_flops,
            "memory_bytes": memory_bytes,
            "arithmetic_intensity": round(arithmetic_intensity, 4),
            "bottleneck": bottleneck,
            "achieved_flops": round(achieved_flops, 4),
            "utilization_percent": round(utilization_percent, 4),
        }

    return {
        "ridge_point": round(ridge_point, 4),
        "prefill": analyze_phase(sequence_length),
        "decode": analyze_phase(batch_size),
    }