```@meta
CurrentModule = NsightSystems
```

# NVIDIA reports and recipes

```@contents
Pages = ["reports.md"]
Depth = 2:2
```

Use this page to find a function by its name in Nsight Systems 2026.6.1.
The first column gives NVIDIA's name. Follow the Julia link to see the
arguments, required inputs, and return values. See [Analyzing reports](@ref)
for instructions on opening a SQLite export.

## CUDA, NVTX, and MPI reports

Each function below accepts a [`Report`](@ref) directly. The last column shows
the inputs you can use when you already have the relevant tables or traces.

| NVIDIA report or recipe | Julia function | Other inputs |
| --- | --- | --- |
| `cuda_gpu_trace` | [`gpu_trace`](@ref) | Exported tables or database |
| `cuda_api_trace` | [`api_trace`](@ref) | Exported tables or database |
| `cuda_gpu_sum` | [`gpu_summary`](@ref) | GPU trace |
| `cuda_gpu_kern_sum` | [`kernel_summary`](@ref) | GPU trace |
| `cuda_gpu_kern_gb_sum` | [`kernel_grid_block_summary`](@ref) | GPU trace |
| `cuda_gpu_kern_hist` | [`kernel_histogram`](@ref) | GPU trace |
| `cuda_gpu_mem_size_sum` | [`memory_size_summary`](@ref) | GPU trace |
| `cuda_gpu_mem_time_sum` | [`memory_time_summary`](@ref) | GPU trace |
| `cuda_api_sum` | [`api_summary`](@ref) | CUDA API trace |
| `cuda_api_gpu_sum` | [`api_gpu_summary`](@ref) | CUDA API and GPU traces |
| `cuda_kern_exec_trace` | [`kernel_execution_trace`](@ref) | CUDA API and GPU traces |
| `cuda_kern_exec_sum` | [`kernel_execution_summary`](@ref) | Matched launches |
| `cuda_gpu_time_util_map` | [`gpu_time_utilization`](@ref) | GPU trace |
| `gpu_gaps` | [`gpu_gaps`](@ref) | GPU trace |
| `nvtx_sum` | [`nvtx_summary`](@ref) | Exported tables or database |
| `osrt_sum` | [`os_runtime_summary`](@ref) | Exported tables or database |
| `mpi_event_trace` | [`mpi_event_trace`](@ref) | Exported tables or database |
| `mpi_event_sum` | [`mpi_event_summary`](@ref) | Exported tables or database |
| `mpi_msg_size_sum` | [`mpi_message_size_summary`](@ref) | Exported tables or database |

Time summaries divide each group's duration by the sum of the included
durations. They retain overlapping calls, use sample standard deviation
(zero for a single observation), and return zero fractions if the total is
zero. They keep full precision instead of rounding for terminal display.
The CUDA time summaries include zero-duration calls. `kernel_histogram`
returns one sample per positive kernel duration for binning in Julia.
Formatted reports may have already rounded their times or byte counts.

Use `kernel_histogram(report; include_zero=true)` for the newer distribution
including zero-duration launches. `kernel_duration_summary(report)` computes
the median, 95th percentile, maximum and 95th-percentile-to-median ratio.

## Additional SQLite analyses

Pass the report as the first argument. Pacing functions for kernels and
NVTX also take a name. Each function analyzes one export. For differences
in binning and rounding, see [Definitions and conventions](@ref).

| NVIDIA analysis | Julia function | Data or scope |
| --- | --- | --- |
| `gpu_metric_util_map` | [`gpu_utilization`](@ref) | Sampled hardware percentages |
| `gpu_metric_util_sum` | [`gpu_metric_summary`](@ref) | GPU counters, optionally grouped by kernel or NVTX label |
| `cuda_gpu_kern_pace` | [`kernel_pace`](@ref) | Successive launches with the same short name |
| `cuda_green_context_sum` | [`green_context_summary`](@ref) | Green context metadata |
| `um_cpu_page_faults_sum` | [`unified_memory_cpu_page_fault_summary`](@ref) | CPU faults by instruction and source |
| `um_sum` | [`unified_memory_summary`](@ref) | Page faults and migrations by address |
| `um_total_sum` | [`unified_memory_total_summary`](@ref) | Fault and byte totals |
| `syscall_sum` | [`syscall_summary`](@ref) | Completed system calls |
| `openmp_sum` | [`openmp_summary`](@ref) | OpenMP event tables |
| `openacc_sum` | [`openacc_summary`](@ref) | OpenACC event tables |
| `nvtx_pushpop_trace` | [`nvtx_push_pop_trace`](@ref) | Nested ranges, children and self time |
| `nvtx_pushpop_sum` | [`nvtx_push_pop_summary`](@ref) | Push/pop ranges |
| `nvtx_startend_sum` | [`nvtx_start_end_summary`](@ref) | Start/end ranges |
| `nvtx_gpu_proj_trace` | [`nvtx_gpu_projection_trace`](@ref) | GPU work launched within NVTX ranges |
| `nvtx_gpu_proj_sum` | [`nvtx_gpu_projection_summary`](@ref) | Projected range statistics |
| `nvtx_kern_sum` | [`nvtx_kernel_summary`](@ref) | Kernel membership in NVTX ranges |
| `nvtx_pace` | [`nvtx_pace`](@ref) | Successive named ranges |
| `nvtx_gpu_proj_pace` | [`nvtx_gpu_projection_pace`](@ref) | Successive projected ranges |
| `nvtx_cpu_topdown` | [`nvtx_cpu_topdown`](@ref) | Arm CPU performance counters inside push/pop ranges |

NVTX projection matches same-thread runtime calls contained in each range
to GPU operations using their process and correlation IDs. It does not
expand CUDA graph metadata. CPU top-down analysis requires scheduling
events, Arm CPU metadata and performance monitoring unit samples from a
supported core model on one machine and VM.

## Communication, network and storage

| NVIDIA analysis | Julia function | Data or scope |
| --- | --- | --- |
| `mpi_sum` | [`mpi_summary`](@ref) | MPI times grouped by resolved operation |
| `mpi_gpu_time_util_map` | [`mpi_gpu_time_utilization`](@ref) | MPI and kernel coverage and overlap |
| `ucx_gpu_time_util_map` | [`ucx_gpu_time_utilization`](@ref) | UCX and kernel coverage and overlap |
| `nccl_sum` | [`nccl_summary`](@ref) | Legacy and payload-based NCCL ranges |
| `nccl_gpu_proj_sum` | [`nccl_gpu_projection_summary`](@ref) | GPU work attributed to NCCL |
| `nccl_gpu_overlap_trace` | [`nccl_gpu_overlap_trace`](@ref) | Communication and compute intervals |
| `nccl_gpu_time_util_map` | [`nccl_gpu_time_utilization`](@ref) | Communication kernel coverage |
| `nccl_pace` | [`nccl_pace`](@ref) | Repeated collectives |
| `nccl_straggler` | [`nccl_straggler_trace`](@ref) | Timing across recorded ranks |
| `network_congestion` | [`network_congestion`](@ref) | NIC and switch congestion |
| `network_sum` | [`network_summary`](@ref) | NIC and switch metrics |
| `network_traffic_map` | [`network_traffic_map`](@ref) | Traffic by device and bin |
| `network_map_aws` | [`network_map_aws`](@ref) | AWS RDMA counters |
| `nvlink_sum` | [`nvlink_summary`](@ref) | Positive NVLink samples |
| `storage_util_map` | [`storage_utilization_map`](@ref) | NVTX storage and S3 counter samples |
| `file_access_sum` | [`file_access_summary`](@ref) | Read/write totals by file descriptor |
| `s3_access_sum` | [`s3_access_summary`](@ref) | Object operations from S3 NVTX payloads |

`nccl_trace(report)` exposes decoded NCCL events. Only ranks recorded
together can be compared here. File and S3 summaries omit the upstream
notebook's per-event NVTX correlations. JSON.jl parses event payloads
in Julia.

## Graphics and video

| NVIDIA analysis | Julia function | Data or scope |
| --- | --- | --- |
| `dx11_pix_sum` | [`dx11_pix_summary`](@ref) | Direct3D 11 PIX CPU ranges |
| `dx12_pix_sum` | [`dx12_pix_summary`](@ref) | Direct3D 12 PIX CPU ranges |
| `dx12_gpu_marker_sum` | [`dx12_gpu_marker_summary`](@ref) | Direct3D 12 GPU markers |
| `opengl_khr_gpu_range_sum` | [`opengl_khr_gpu_range_summary`](@ref) | GPU KHR ranges |
| `opengl_khr_range_sum` | [`opengl_khr_range_summary`](@ref) | CPU KHR ranges |
| `vulkan_api_trace` | [`vulkan_api_trace`](@ref) | Vulkan calls and thread metadata |
| `vulkan_api_sum` | [`vulkan_api_summary`](@ref) | Completed Vulkan calls |
| `vulkan_gpu_marker_sum` | [`vulkan_gpu_marker_summary`](@ref) | GPU markers |
| `vulkan_marker_sum` | [`vulkan_marker_summary`](@ref) | CPU markers |
| `nvvideo_api_sum` | [`nvvideo_api_summary`](@ref) | Video API calls |
| `wddm_queue_sum` | [`wddm_queue_summary`](@ref) | DMA and queue packets |
| `gpu_vram_usage_trace` | [`gpu_vram_usage_trace`](@ref) | VRAM usage, budget and commitment counters |
| `gfx_api_analysis` | [`gfx_api_analysis`](@ref) | API calls and groups of calls |
| `gfx_frame_analysis` | [`gfx_frame_analysis`](@ref) | Frame durations, slow episodes and baseline |
| `gfx_hotspot` | [`gfx_hotspot`](@ref) | Frame selection and CPU activity |

Use `cpu_frames(report)` to inspect presentation intervals. Graphics analyses
cover recorded frame markers, CPU samples and confirmed scheduled time.
They omit the vendor viewer, wake-stack and wait-state attribution, and
per-resource VRAM lifetimes.

## Performance diagnostics

| NVIDIA rule | Julia function | What it checks |
| --- | --- | --- |
| `cuda_api_sync` | [`api_synchronizations`](@ref) | Device and stream waits |
| `cuda_memcpy_async` | [`asynchronous_memcpy`](@ref) | Asynchronous copies involving pageable memory |
| `cuda_memcpy_sync` | [`synchronous_memcpy`](@ref) | Blocking copies |
| `cuda_memset_sync` | [`synchronous_memset`](@ref) | Blocking sets |
| `dx12_mem_ops` | [`dx12_memory_operations`](@ref) | Direct3D 12 memory operations |
| `gpu_gaps` | [`gpu_gap_diagnostics`](@ref) | Gaps after accounting for recorded profiler overhead |
| `gpu_time_util` | [`low_gpu_utilization`](@ref) | Low summed GPU activity in time chunks |

These functions return candidate events for inspection. Use `rows=-1` to
retain every match and the optional `nvtx` argument to select a completed
range. The utilization rule sums concurrent
operations, so its percentage can exceed 100.

The upstream `diff` recipe reads precomputed results from two runs.
It is outside this single-export interface, as are distributed execution,
automatic conversion of native captures and notebook generation.
