/* BioCompute Platform stable C ABI.
 *
 * All functions return 0 on success and a nonzero bc error code on failure;
 * bc_last_error() then describes the failure (thread-local). Tensor handles
 * own a reference to the underlying tensor and must be released with
 * bc_tensor_free(). Strings returned as const char* stay valid until the next
 * call of the same function on the same thread.
 *
 * ABI version 1. Additions keep the version; removals or signature changes
 * increment BIOCOMPUTE_ABI_VERSION. Callers should check bc_abi_version().
 */
#ifndef BIOCOMPUTE_H
#define BIOCOMPUTE_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(BIOCOMPUTE_BUILDING)
#define BC_API __declspec(dllexport)
#else
#define BC_API __declspec(dllimport)
#endif
#else
#define BC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bc_tensor_s* bc_tensor;
typedef struct bc_checkpoint_s* bc_checkpoint;

enum bc_dtype { BC_F32 = 0, BC_F16 = 1, BC_F64 = 2, BC_I32 = 3, BC_I8 = 4 };
enum bc_status {
    BC_OK = 0, BC_INVALID_ARGUMENT = 1, BC_SHAPE_MISMATCH = 2, BC_DTYPE_MISMATCH = 3, BC_DEVICE_MISMATCH = 4,
    BC_UNSUPPORTED = 5, BC_OUT_OF_MEMORY = 6, BC_DEVICE_LOST = 7, BC_IO = 8, BC_INTERNAL = 9, BC_INTERRUPTED = 10,
    BC_VERSION_MISMATCH = 11
};
#define BC_MAX_RANK 16

/* ---- library ------------------------------------------------------------ */
BC_API int bc_abi_version(void);
BC_API const char* bc_version(void);
BC_API const char* bc_last_error(void);
BC_API int bc_last_error_code(void);
BC_API int bc_manual_seed(uint64_t seed);
BC_API const char* bc_rng_state(void);            /* serialized default RNG state */
BC_API int bc_set_rng_state(const char* state);
BC_API int bc_set_fallback_policy(int policy); /* 0 allow, 1 warn, 2 error */
BC_API int bc_grad_enabled(void);
BC_API int bc_set_grad_enabled(int enabled);    /* returns the previous mode */
BC_API const char* bc_ops_json(void);
BC_API const char* bc_functions_json(void);

/* ---- devices -------------------------------------------------------------- */
BC_API const char* bc_devices_json(void);
BC_API int bc_set_default_device(const char* device);
BC_API const char* bc_device_stats_json(const char* device);
BC_API int bc_device_reset_stats(const char* device);
BC_API int bc_device_synchronize(const char* device);
BC_API int bc_device_reset(const char* device);
BC_API int bc_device_set_memory_limit(const char* device, uint64_t bytes);
BC_API int bc_device_release_cached(const char* device);
BC_API const char* bc_transfer_probe_json(const char* device, uint64_t bytes);

/* ---- tensors -------------------------------------------------------------- */
BC_API int bc_tensor_empty(const int64_t* shape, int rank, int dtype, const char* device, bc_tensor* out);
BC_API int bc_tensor_full(const int64_t* shape, int rank, double value, int dtype, const char* device, bc_tensor* out);
BC_API int bc_tensor_randn(const int64_t* shape, int rank, int dtype, const char* device, bc_tensor* out);
BC_API int bc_tensor_rand(const int64_t* shape, int rank, int dtype, const char* device, bc_tensor* out);
BC_API int bc_tensor_from_buffer(const void* data, int src_dtype, const int64_t* shape, int rank, int dtype,
                                 const char* device, bc_tensor* out);
BC_API void bc_tensor_free(bc_tensor t);
BC_API int bc_tensor_info(bc_tensor t, int* rank, int64_t* shape, int64_t* strides, int64_t* offset, int* dtype,
                          int* requires_grad, int* is_leaf);
BC_API const char* bc_tensor_device(bc_tensor t);
BC_API uint64_t bc_tensor_id(bc_tensor t); /* identity of the tensor (shared by handles) */
BC_API int bc_tensor_read(bc_tensor t, void* dst, size_t bytes);         /* dense row-major copy */
BC_API int bc_tensor_write(bc_tensor t, const void* src, size_t bytes);  /* in place */
BC_API int bc_tensor_set_requires_grad(bc_tensor t, int requires_grad);
BC_API int bc_tensor_grad(bc_tensor t, bc_tensor* out);                  /* *out = NULL if none */
BC_API int bc_tensor_set_grad(bc_tensor t, bc_tensor grad);              /* grad may be NULL */
BC_API int bc_tensor_retain_grad(bc_tensor t);
BC_API int bc_tensor_backward(bc_tensor t, bc_tensor grad, int retain_graph);
BC_API int bc_tensor_detach(bc_tensor t, bc_tensor* out);
BC_API int bc_tensor_to(bc_tensor t, const char* device, int dtype, bc_tensor* out); /* dtype -1 keeps */
BC_API int bc_tensor_assign(bc_tensor dst, bc_tensor src); /* move src's data into dst's identity */

/* Executes a functional API entry (see bc_functions_json) or a registered
 * operation (see bc_ops_json). attrs: "key=value;key=[1,2];name=\"text\"". */
BC_API int bc_call(const char* name, const bc_tensor* inputs, int n_inputs, const char* attrs, bc_tensor* outputs,
                   int max_outputs, int* n_outputs);

/* ---- checkpoints ------------------------------------------------------------ */
BC_API int bc_checkpoint_save(const char* path, const char* const* names, const bc_tensor* tensors, int n,
                              const char* metadata_json);
BC_API int bc_checkpoint_open(const char* path, bc_checkpoint* out);
BC_API void bc_checkpoint_close(bc_checkpoint c);
BC_API const char* bc_checkpoint_header_json(bc_checkpoint c);
BC_API int bc_checkpoint_load(bc_checkpoint c, const char* name, const char* device, bc_tensor* out);

#ifdef __cplusplus
}
#endif

#endif /* BIOCOMPUTE_H */
