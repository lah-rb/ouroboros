# The host side of a streamed token (`perf_20261129_091105`)

Generation 102.4 s (63.9 to 166.3 s after the process started); the switch slice 110.0 to 128.2 s; a token 401.46 ms.

## On the CPUs, all 32, the core 96 s of the generation (788377 samples, weighted by their cycles)

`llama-completion` uses 4.17 CPUs by the scheduler's counters; the other rows are scaled from their cycles.

**CPUs in use, by program**

| | CPUs | share |
|---|---|---|
| llama-completion | 4.17 | 90.7 % |
| code | 0.09 | 2.0 % |
| gnome-shell | 0.08 | 1.7 % |
| perf | 0.07 | 1.4 % |
| Task Runner for | 0.04 | 1.0 % |
| tokio-runtime-w | 0.04 | 0.9 % |
| pipewiresrc53:s | 0.04 | 0.8 % |
| V8Worker | 0.03 | 0.6 % |
| ThreadPoolForeg | 0.01 | 0.2 % |
| Compositor | 0.01 | 0.2 % |
| VizCompositorTh | 0.01 | 0.2 % |
| docker | 0.01 | 0.2 % |
| flatpak-spawn | 0.00 | 0.1 % |
| claude | 0.00 | 0.1 % |
| KMS thread | 0.00 | 0.1 % |
| all | 4.60 | |

**`llama-completion`'s CPU time by what it is doing**

| | CPUs | share |
|---|---|---|
| NVIDIA user libraries (libcuda and others) | 3.25 | 77.9 % |
| kernel: the read path (block layer, md, NVMe) | 0.41 | 9.8 % |
| clock reads (vdso; libcuda's spin loop reads the clock) | 0.32 | 7.7 % |
| kernel: futex (thread hand-offs) | 0.04 | 1.0 % |
| kernel: IOMMU (map, unmap, flush) | 0.04 | 1.0 % |
| libc | 0.03 | 0.8 % |
| kernel: other | 0.03 | 0.8 % |
| llama.cpp's own code | 0.02 | 0.5 % |
| other user code (inlined) | 0.01 | 0.3 % |
| kernel: the NVIDIA driver | 0.01 | 0.2 % |
| kernel: scheduler | 0.01 | 0.2 % |
| kernel: idle | 0.00 | 0.0 % |
| all | 4.17 | |

**Everything else's CPU time by what it is doing**

| | CPUs | share |
|---|---|---|
| other user code (code) | 0.13 | 30.5 % |
| kernel: other | 0.11 | 26.7 % |
| libc | 0.05 | 12.6 % |
| other user code (perf) | 0.03 | 8.1 % |
| NVIDIA user libraries (libcuda and others) | 0.03 | 7.7 % |
| kernel: the NVIDIA driver | 0.03 | 5.8 % |
| clock reads (vdso; libcuda's spin loop reads the clock) | 0.01 | 3.0 % |
| other user code (librustdesk.so) | 0.01 | 2.1 % |
| other user code (inlined) | 0.01 | 2.0 % |
| kernel: scheduler | 0.01 | 1.4 % |
| all | 0.43 | |

IOMMU work: 1.51 % of the busy cycles (0.070 CPUs, 28.1 ms of CPU a token). By program and leaf: llama-completion `__map_range_leaf` 24 %; swapper `__unmap_range` 17 %; llama-completion `clflush_cache_range` 11 %; swapper `clflush_cache_range` 8 %; llama-completion `__map_range` 6 %; llama-completion `alloc_iova_fast` 4 %; swapper `make_range_ul` 3 %; swapper `__raw_spin_lock_irqsave` 3 %

**`llama-completion`'s hottest leaf symbols**

| library | symbol | CPUs | share of its samples |
|---|---|---|---|
| libcuda.so.595.99.02 | `[unknown]` | 3.241 | 77.7 % |
| [vdso] | `[unknown]` | 0.317 | 7.6 % |
| [kernel.kallsyms] | `try_get_folio` | 0.029 | 0.7 % |
| [kernel.kallsyms] | `bio_split_io_at` | 0.019 | 0.4 % |
| [kernel.kallsyms] | `try_grab_folio_fast` | 0.018 | 0.4 % |
| [kernel.kallsyms] | `gup_fast_pte_range` | 0.018 | 0.4 % |
| libc.so.6 | `clock_gettime@@GLIBC_2.17` | 0.017 | 0.4 % |
| [kernel.kallsyms] | `__map_range_leaf` | 0.017 | 0.4 % |
| [kernel.kallsyms] | `bio_set_pages_dirty` | 0.015 | 0.4 % |
| [kernel.kallsyms] | `perf_iterate_ctx` | 0.014 | 0.3 % |
| [kernel.kallsyms] | `__iomap_dio_rw` | 0.011 | 0.3 % |
| [kernel.kallsyms] | `folio_unlock` | 0.010 | 0.2 % |
| [kernel.kallsyms] | `blk_map_iter_next` | 0.010 | 0.2 % |
| [kernel.kallsyms] | `iov_iter_extract_bvecs` | 0.008 | 0.2 % |
| [kernel.kallsyms] | `os_xsave` | 0.007 | 0.2 % |
| [kernel.kallsyms] | `clflush_cache_range` | 0.007 | 0.2 % |
| [kernel.kallsyms] | `psi_group_change` | 0.007 | 0.2 % |
| [kernel.kallsyms] | `noop_dirty_folio` | 0.007 | 0.2 % |
| [nvme] | `nvme_pci_setup_data_prp` | 0.007 | 0.2 % |
| [kernel.kallsyms] | `__raw_spin_lock_irqsave` | 0.006 | 0.1 % |
| [kernel.kallsyms] | `__schedule` | 0.006 | 0.1 % |
| [kernel.kallsyms] | `restore_fpregs_from_fpstate` | 0.005 | 0.1 % |
| [kernel.kallsyms] | `folio_mapping` | 0.005 | 0.1 % |
| [kernel.kallsyms] | `get_contig_folio_len` | 0.005 | 0.1 % |
| libc.so.6 | `pthread_mutex_lock@@GLIBC_2.2.5` | 0.005 | 0.1 % |
| [vdso] | `__vdso_clock_gettime` | 0.005 | 0.1 % |
| [kernel.kallsyms] | `mod_node_page_state` | 0.005 | 0.1 % |
| libcuda.so.595.99.02 | `clock_gettime@plt` | 0.004 | 0.1 % |
| [kernel.kallsyms] | `entry_SYSRETQ_unsafe_stack` | 0.004 | 0.1 % |
| [kernel.kallsyms] | `ext4_sb_block_valid` | 0.004 | 0.1 % |

## Each group of threads: the 15.0 s slice (37.4 tokens), ms a token summed over the group's threads

### workers: libcuda.so.595.99.02:[unknown], [vdso]:[unknown], libc.so.6:clock_gettime@@GLIBC_2.17 (16 threads)

On the CPU 1234.1 ms a token in the slice (19.2 % of the group's time); over the whole core of the generation 1402.8 ms a token (the scheduler's counters), runnable but waiting for a CPU 5.17 ms. 2947 switches a token.

| on the CPU, by what it is doing | share | ms a token |
|---|---|---|
| NVIDIA user libraries (libcuda and others) | 89.2 % | 1251.37 |
| clock reads (vdso; libcuda's spin loop reads the clock) | 8.8 % | 124.06 |
| libc | 0.6 % | 7.93 |
| kernel: futex (thread hand-offs) | 0.6 % | 7.84 |
| llama.cpp's own code | 0.2 % | 2.75 |
| kernel: other | 0.2 % | 2.66 |
| kernel: scheduler | 0.2 % | 2.52 |
| other user code (inlined) | 0.1 % | 1.95 |

| off the CPU, by why | ms a token |
|---|---|
| futex: waiting for another thread (condition variable) | 5174.1 |
| other: ? | 6.4 |
| futex: a contended mutex | 4.2 |
| preempted (still runnable) | 1.5 |

User frames at the switches (as far as the unwinder gets): `__syscall_cancel_arch_end < __futex_abstimed_wait_common < __GI___futex_abstimed_wait_cancelable64 < __pthread_cond_wait_common < pthread_cond_wait@@GLIBC_2.3.2` ×98712; `futex_wait < __GI___lll_lock_wait < llama_moe_stream::ram_acquire(int, int, bool&) < [unknown]` ×6287; `[unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < cuStreamSynchronize < [unknown] < cudaStreamSynchron` ×1309; `futex_wait < __GI___lll_lock_wait < llama_moe_stream::worker_loop() < [unknown]` ×1015; `futex_wait < __GI___lll_lock_wait < __pthread_cond_wait_common < pthread_cond_wait@@GLIBC_2.3.2 < llama_moe_stream::worker_loop() < [unknown]` ×864

Hottest leaves: libcuda.so.595.99.02 `[unknown]` 89 %; [vdso] `[unknown]` 9 %; libc.so.6 `clock_gettime@@GLIBC_2.17` 0 %; [vdso] `__vdso_clock_gettime` 0 %; libcuda.so.595.99.02 `clock_gettime@plt` 0 %; libllama.so.0.6.0 `llama_moe_stream::ram_acquire(int, int, bool&)` 0 %; [kernel.kallsyms] `perf_iterate_ctx` 0 %; inlined `lll_mutex_unlock_optimized` 0 %

Hottest kernel leaves: `perf_iterate_ctx` 0.0 %; `task_h_load` 0.0 %; `_nv046207rm` 0.0 %; `futex_wake` 0.0 %; `update_curr` 0.0 %; `select_idle_core.isra.0` 0.0 %; `psi_group_change` 0.0 %; `entry_SYSRETQ_unsafe_stack` 0.0 %; `idle_cpu` 0.0 %; `futex_wake_mark` 0.0 %

### the readers (they block in pread) (32 threads)

On the CPU 273.2 ms a token in the slice (2.1 % of the group's time); over the whole core of the generation 235.3 ms a token (the scheduler's counters), runnable but waiting for a CPU 8.53 ms. 33539 switches a token.

| on the CPU, by what it is doing | share | ms a token |
|---|---|---|
| kernel: the read path (block layer, md, NVMe) | 78.5 % | 184.59 |
| kernel: IOMMU (map, unmap, flush) | 7.6 % | 17.86 |
| kernel: other | 4.6 % | 10.86 |
| kernel: futex (thread hand-offs) | 4.1 % | 9.56 |
| libc | 1.8 % | 4.30 |
| kernel: the NVIDIA driver | 1.4 % | 3.24 |
| other user code (inlined) | 1.3 % | 3.09 |
| llama.cpp's own code | 0.7 % | 1.71 |

| off the CPU, by why | ms a token |
|---|---|
| a drive's read (pread, O_DIRECT) | 8785.1 |
| futex: waiting for another thread (condition variable) | 3767.4 |
| other: ? | 14.2 |
| futex: a contended mutex | 4.2 |
| preempted (still runnable) | 1.0 |

User frames at the switches (as far as the unwinder gets): `__syscall_cancel_arch_end < __libc_pread < llama_moe_stream::reader_loop()` ×1136655; `__syscall_cancel_arch_end < __futex_abstimed_wait_common < __GI___futex_abstimed_wait_cancelable64 < __pthread_cond_wait_common < pthread_cond_wait@@GLIBC_2.3.2` ×98916; `futex_wait < __GI___lll_lock_wait < __pthread_cond_wait_common < pthread_cond_wait@@GLIBC_2.3.2 < llama_moe_stream::reader_loop()` ×14477; `__syscall_cancel_arch_end < __libc_pread < llama_moe_stream::reader_loop() < [unknown]` ×2351; `futex_wait < __GI___lll_lock_wait < llama_moe_stream::reader_loop()` ×1199

Hottest leaves: [kernel.kallsyms] `try_get_folio` 6 %; [kernel.kallsyms] `bio_split_io_at` 4 %; [kernel.kallsyms] `try_grab_folio_fast` 4 %; [kernel.kallsyms] `gup_fast_pte_range` 3 %; [kernel.kallsyms] `__map_range_leaf` 3 %; [kernel.kallsyms] `bio_set_pages_dirty` 3 %; [kernel.kallsyms] `perf_iterate_ctx` 2 %; [kernel.kallsyms] `__iomap_dio_rw` 2 %

Hottest kernel leaves: `try_get_folio` 5.7 %; `bio_split_io_at` 3.6 %; `try_grab_folio_fast` 3.5 %; `gup_fast_pte_range` 3.5 %; `__map_range_leaf` 3.2 %; `bio_set_pages_dirty` 2.8 %; `perf_iterate_ctx` 2.3 %; `__iomap_dio_rw` 2.1 %; `folio_unlock` 2.0 %; `blk_map_iter_next` 1.9 %

### the main thread (1 thread)

On the CPU 34.3 ms a token in the slice (8.5 % of the group's time); over the whole core of the generation 35.5 ms a token (the scheduler's counters), runnable but waiting for a CPU 0.02 ms. 337 switches a token.

| on the CPU, by what it is doing | share | ms a token |
|---|---|---|
| NVIDIA user libraries (libcuda and others) | 77.0 % | 27.33 |
| llama.cpp's own code | 9.0 % | 3.20 |
| clock reads (vdso; libcuda's spin loop reads the clock) | 7.0 % | 2.47 |
| libc | 2.9 % | 1.01 |
| kernel: futex (thread hand-offs) | 2.0 % | 0.72 |
| other user code (inlined) | 1.4 % | 0.51 |
| kernel: other | 0.4 % | 0.16 |
| kernel: scheduler | 0.1 % | 0.04 |

| off the CPU, by why | ms a token |
|---|---|
| futex: waiting for another thread (condition variable) | 366.7 |
| other: ? | 0.3 |
| preempted (still runnable) | 0.1 |

User frames at the switches (as far as the unwinder gets): `__syscall_cancel_arch_end < __futex_abstimed_wait_common < __GI___futex_abstimed_wait_cancelable64 < __pthread_cond_wait_common < pthread_cond_wait@@GLIBC_2.3.2` ×12504; `[unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < cuStreamSynchronize < [unknown] < cudaStreamSynchron` ×31; `[unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < cuStreamSynchronize < [unknown] < cudaStreamSynchronize < ggml_b` ×13; `[unknown] < [unknown] < [unknown] < [unknown] < [unknown] < [unknown] < cuStreamSynchronize < [unknown] < cudaStreamSynchronize < ggml_backend_cuda_synchronize(` ×7; `[unknown] < [unknown] < [unknown] < [unknown] < [unknown] < cuStreamSynchronize < [unknown] < cudaStreamSynchronize < ggml_backend_cuda_synchronize(ggml_backend` ×5

Hottest leaves: libcuda.so.595.99.02 `[unknown]` 76 %; [vdso] `[unknown]` 7 %; libggml-base.so.0.26.0 `ggml_backend_meta_get_split_state(ggml_backend_meta_simple_tensor_cont` 3 %; libc.so.6 `__memcmp_avx2_movbe` 2 %; libggml-base.so.0.26.0 `ggml_backend_meta_buffer_simple_tensor(ggml_tensor const*, unsigned lo` 1 %; libggml-cuda.so.0.26.0 `ggml_cuda_graph_update_required(ggml_backend_cuda_context*, ggml_cgrap` 1 %; libggml-base.so.0.26.0 `ggml_backend_meta_graph_compute(ggml_backend*, ggml_cgraph*)` 1 %; inlined `lll_mutex_unlock_optimized` 1 %

Hottest kernel leaves: `perf_iterate_ctx` 0.2 %; `psi_group_change` 0.1 %; `futex_wake` 0.1 %; `os_xsave` 0.1 %; `select_task_rq` 0.1 %; `finish_task_switch.isra.0` 0.1 %; `entry_SYSRETQ_unsafe_stack` 0.1 %; `ttwu_queue_wakelist` 0.1 %; `restore_fpregs_from_fpstate` 0.1 %; `wake_q_add_safe` 0.1 %

### NVIDIA's own service threads (3 threads)

On the CPU 0.4 ms a token in the slice (0.0 % of the group's time); over the whole core of the generation 0.8 ms a token (the scheduler's counters), runnable but waiting for a CPU 0.03 ms. 33 switches a token.

| on the CPU, by what it is doing | share | ms a token |
|---|---|---|
| kernel: other | 36.7 % | 0.30 |
| kernel: scheduler | 21.2 % | 0.17 |
| NVIDIA user libraries (libcuda and others) | 16.5 % | 0.14 |
| kernel: the NVIDIA driver | 13.7 % | 0.11 |
| other user code (inlined) | 5.6 % | 0.05 |
| libc | 5.4 % | 0.04 |
| clock reads (vdso; libcuda's spin loop reads the clock) | 1.0 % | 0.01 |

| off the CPU, by why | ms a token |
|---|---|
| poll (waiting on a descriptor) | 1195.0 |
| preempted (still runnable) | 0.0 |

User frames at the switches (as far as the unwinder gets): `__syscall_cancel_arch_end < __poll < [unknown] < [unknown] < [unknown] < start_thread < __GI___clone3` ×1241; `__internal_syscall_cancel < __syscall_cancel < __poll < [unknown] < [unknown] < [unknown] < start_thread < __GI___clone3` ×1

Hottest leaves: libcuda.so.595.99.02 `[unknown]` 16 %; [kernel.kallsyms] `fdget` 7 %; [kernel.kallsyms] `fput` 5 %; [kernel.kallsyms] `completion_done` 5 %; [kernel.kallsyms] `perf_iterate_ctx` 4 %; [kernel.kallsyms] `__raw_spin_lock_irqsave` 3 %; [kernel.kallsyms] `__pollwait` 3 %; [kernel.kallsyms] `os_xsave` 3 %

Hottest kernel leaves: `fdget` 6.7 %; `fput` 5.2 %; `completion_done` 4.6 %; `perf_iterate_ctx` 3.8 %; `__raw_spin_lock_irqsave` 3.5 %; `__pollwait` 3.4 %; `os_xsave` 2.8 %; `nvidia_poll` 2.2 %; `restore_fpregs_from_fpstate` 2.1 %; `pipe_poll` 2.0 %

### idle threads (asleep through the slice) (3 threads)

On the CPU 0.0 ms a token in the slice (0.0 % of the group's time); over the whole core of the generation 0.0 ms a token (the scheduler's counters), runnable but waiting for a CPU 0.00 ms. 3 switches a token.

| on the CPU, by what it is doing | share | ms a token |
|---|---|---|
| kernel: other | 72.2 % | 0.04 |
| libc | 14.8 % | 0.01 |
| kernel: futex (thread hand-offs) | 10.2 % | 0.00 |
| clock reads (vdso; libcuda's spin loop reads the clock) | 1.6 % | 0.00 |
| NVIDIA user libraries (libcuda and others) | 1.2 % | 0.00 |

| off the CPU, by why | ms a token |
|---|---|
| futex: waiting for another thread (condition variable) | 1163.2 |
| other: ? | 10.8 |

User frames at the switches (as far as the unwinder gets): `__syscall_cancel_arch_end < __futex_abstimed_wait_common < __GI___futex_abstimed_wait_cancelable64 < __pthread_cond_wait_common < pthread_cond_timedwait@@GLIBC_` ×60; `__syscall_cancel_arch_end < __futex_abstimed_wait_common < __GI___futex_abstimed_wait_cancelable64 < __pthread_cond_wait_common < pthread_cond_wait@@GLIBC_2.3.2` ×37

Hottest leaves: [kernel.kallsyms] `do_syscall_64` 18 %; [kernel.kallsyms] `__raw_spin_lock_irqsave` 16 %; libc.so.6 `__internal_syscall_cancel` 13 %; [kernel.kallsyms] `ext4_inode_table` 12 %; [kernel.kallsyms] `errseq_check` 12 %; [kernel.kallsyms] `fdget_pos` 8 %; [kernel.kallsyms] `perf_event_groups_first` 3 %; [kernel.kallsyms] `send_to_group` 3 %

Hottest kernel leaves: `do_syscall_64` 18.4 %; `__raw_spin_lock_irqsave` 16.5 %; `ext4_inode_table` 11.9 %; `errseq_check` 11.7 %; `fdget_pos` 8.0 %; `perf_event_groups_first` 3.5 %; `send_to_group` 2.7 %; `__ext4_mark_inode_dirty` 2.2 %; `timerqueue_add` 2.2 %; `idle_cpu` 1.8 %

### threads not seen through the slice (2 threads)

On the CPU 0.0 ms a token in the slice (0.0 % of the group's time); over the whole core of the generation 0.0 ms a token (the scheduler's counters), runnable but waiting for a CPU 0.00 ms. 0 switches a token.

## The main thread on the CPU, with full call chains (681 samples in the slice)

The main thread is on the CPU 35.5 ms of a token's 401.46 ms.

| owner | share | ms a token |
|---|---|---|
| inside the NVIDIA libraries and driver | 83.2 % | 29.51 |
| llama.cpp's own code | 16.8 % | 5.97 |

| the deepest llama.cpp or NVIDIA frame | share | ms a token |
|---|---|---|
| inside: `libcuda.so.595.99.02` | 82.3 % | 29.20 |
| llama.cpp's: `llama_moe_stream_remap(ggml_tensor*, ggml_tensor const*, int, int, void*)` | 5.0 % | 1.78 |
| llama.cpp's: `ggml_backend_meta_get_split_state(ggml_backend_meta_simple_tensor_container&, ggml_tensor const*, bo` | 3.9 % | 1.38 |
| llama.cpp's: `ggml_cuda_graph_update_required(ggml_backend_cuda_context*, ggml_cgraph*)` | 2.1 % | 0.73 |
| llama.cpp's: `ggml_backend_meta_buffer_simple_tensor(ggml_tensor const*, unsigned long)` | 1.0 % | 0.34 |
| inside: `libcudart.so.12.4.127` | 0.9 % | 0.31 |
| llama.cpp's: `ggml_backend_meta_graph_compute(ggml_backend*, ggml_cgraph*)` | 0.8 % | 0.30 |
| llama.cpp's: `common_sampler_sample(common_sampler*, llama_context*, int, bool)` | 0.4 % | 0.15 |
| llama.cpp's: `ggml_backend_cuda_context::cuda_graph(void const*)` | 0.3 % | 0.10 |
| llama.cpp's: `ggml_backend_cuda_graph_compute(ggml_backend*, ggml_cgraph*)` | 0.3 % | 0.10 |
| llama.cpp's: `llama_token_data_array_partial_sort_inplace(llama_token_data_array*, int)` | 0.3 % | 0.09 |
| llama.cpp's: `llama_moe_stream::pick_victim_locked(llama_moe_stream_layer&, unsigned char const*) const` | 0.3 % | 0.09 |
| llama.cpp's: `memcmp@plt` | 0.2 % | 0.07 |
| llama.cpp's: `ggml_graph_plan` | 0.2 % | 0.06 |
| llama.cpp's: `std::pair<std::_Rb_tree_iterator<ggml_backend_buffer*>, bool> std::_Rb_tree<ggml_backend_buffer*, gg` | 0.2 % | 0.06 |
| llama.cpp's: `operator delete(void*, unsigned long)` | 0.2 % | 0.06 |
| llama.cpp's: `std::_Rb_tree<ggml_backend_buffer*, ggml_backend_buffer*, std::_Identity<ggml_backend_buffer*>, std:` | 0.2 % | 0.05 |
| llama.cpp's: `ggml_time_us` | 0.1 % | 0.05 |
| llama.cpp's: `operator new(unsigned long)` | 0.1 % | 0.05 |
| llama.cpp's: `ggml_nbytes` | 0.1 % | 0.05 |
| llama.cpp's: `ggml_backend_sched_graph_compute_async` | 0.1 % | 0.05 |
| llama.cpp's: `ggml_is_empty` | 0.1 % | 0.05 |
| llama.cpp's: `llama_kv_cache::get_has_shift() const` | 0.1 % | 0.05 |
| llama.cpp's: `ggml_cuda_info()` | 0.1 % | 0.05 |
| llama.cpp's: `ggml_critical_section_end` | 0.1 % | 0.04 |

| the time inside the NVIDIA libraries, by the llama.cpp function that called in | ms a token |
|---|---|
| `ggml_backend_cuda_synchronize(ggml_backend*)` | 24.38 |
| `ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer*, ggml_tensor*, void const*, unsigned long, unsigned l` | 1.74 |
| `ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline*, ggml_backend**, ggml_tensor**)` | 1.26 |
| `ggml_backend_cuda_graph_compute(ggml_backend*, ggml_cgraph*)` | 0.93 |
| `ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer*, ggml_tensor const*, void*, unsigned long, unsigned l` | 0.65 |
| `(no llama.cpp frame above)` | 0.29 |
| `ggml_cuda_set_device(int)` | 0.26 |

| llama.cpp's own code by its chain of llama.cpp frames (leaf first) | ms a token |
|---|---|
| `llama_moe_stream_remap(ggml_tensor*, ggml_te < ggml_graph_compute_thread.isra.0 < ggml_graph_compute < ggml_backend_cpu_graph_compute(ggml_backend* < ggml_backend_sched_graph_compute_async < llama_context::graph_compute(ggml_cgrap` | 1.78 |
| `ggml_backend_meta_get_split_state(ggml_backe < ggml_backend_meta_get_split_state(ggml_tenso < ggml_backend_meta_graph_compute(ggml_backend < ggml_backend_sched_graph_compute_async < llama_context::graph_compute(ggml_cgraph*, b < l` | 1.09 |
| `ggml_cuda_graph_update_required(ggml_backend < ggml_backend_cuda_graph_compute(ggml_backend < ggml_backend_meta_graph_compute(ggml_backend < ggml_backend_sched_graph_compute_async < llama_context::graph_compute(ggml_cgraph*, b < l` | 0.73 |
| `ggml_backend_meta_buffer_simple_tensor(ggml_ < ggml_backend_meta_graph_compute(ggml_backend < ggml_backend_sched_graph_compute_async < llama_context::graph_compute(ggml_cgraph*, b < llama_context::process_ubatch(llama_ubatch c` | 0.34 |
| `ggml_backend_meta_graph_compute(ggml_backend < ggml_backend_sched_graph_compute_async < llama_context::graph_compute(ggml_cgraph*, b < llama_context::process_ubatch(llama_ubatch c` | 0.30 |
| `ggml_backend_meta_get_split_state(ggml_backe < ggml_backend_meta_get_split_state(ggml_tenso < ggml_backend_meta_buffer_set_tensor(ggml_bac < ggml_backend_sched_graph_compute_async < llama_context::graph_compute(ggml_cgraph*, b < l` | 0.17 |
| `common_sampler_sample(common_sampler*, llama < llama_completion(int, char**) < _start` | 0.15 |
| `ggml_backend_meta_get_split_state(ggml_backe < ggml_backend_meta_get_split_state(ggml_tenso < ggml_backend_meta_graph_compute(ggml_backend < ggml_backend_meta_graph_compute(ggml_backend < ggml_backend_sched_graph_compute_async < l` | 0.12 |
| `ggml_backend_cuda_context::cuda_graph(void c < ggml_cuda_graph_set_enabled(ggml_backend_cud < ggml_backend_cuda_graph_compute(ggml_backend < ggml_backend_meta_graph_compute(ggml_backend < ggml_backend_sched_graph_compute_async < l` | 0.10 |
| `ggml_backend_cuda_graph_compute(ggml_backend < ggml_backend_meta_graph_compute(ggml_backend < ggml_backend_sched_graph_compute_async < llama_context::graph_compute(ggml_cgraph*, b < llama_context::process_ubatch(llama_ubatch c` | 0.10 |
| `llama_token_data_array_partial_sort_inplace( < llama_sampler_top_k_apply(llama_sampler*, ll < llama_sampler_chain_apply(llama_sampler*, ll < common_sampler_sample(common_sampler*, llama < llama_completion(int, char**) < _start` | 0.09 |
| `llama_moe_stream::pick_victim_locked(llama_m < llama_moe_stream_remap(ggml_tensor*, ggml_te < ggml_graph_compute_thread.isra.0 < ggml_graph_compute < ggml_backend_cpu_graph_compute(ggml_backend* < ggml_backend_sched_graph_compute_` | 0.09 |
