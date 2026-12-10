#pragma once
// Host-only stand-in for the Neuron runtime API (the subset glm_model.cpp uses), for host tests without NeuronCores
// or the Neuron SDK: tensors are host buffers, a "NEFF" is a JSON description of a fake graph whose execution
// (fake_nrt.cpp) is a simple, checkable function of its inputs. Not the real libnrt: signatures only.
#include <cstddef>
#include <cstdint>

typedef enum { NRT_SUCCESS = 0, NRT_FAILURE = 1 } NRT_STATUS;
typedef struct nrt_tensor nrt_tensor_t;
typedef struct nrt_model nrt_model_t;
typedef struct nrt_tensor_set nrt_tensor_set_t;
typedef enum { NRT_TENSOR_PLACEMENT_DEVICE = 0 } nrt_tensor_placement_t;
typedef enum { NRT_TENSOR_USAGE_INPUT = 0, NRT_TENSOR_USAGE_OUTPUT = 1 } nrt_tensor_usage_t;
typedef enum { NRT_FRAMEWORK_TYPE_NO_FW = 0 } nrt_framework_type_t;
typedef struct {
    char name[256];
    nrt_tensor_usage_t usage;
    size_t size;
} nrt_tensor_info_t;
typedef struct {
    uint64_t tensor_count;
    nrt_tensor_info_t tensor_array[];
} nrt_tensor_info_array_t;

NRT_STATUS nrt_init(nrt_framework_type_t, const char *, const char *);
NRT_STATUS nrt_tensor_allocate(nrt_tensor_placement_t, int, size_t, const char *, nrt_tensor_t **);
NRT_STATUS nrt_tensor_write(nrt_tensor_t *, const void *, size_t offset, size_t size);
NRT_STATUS nrt_tensor_read(const nrt_tensor_t *, void *, size_t offset, size_t size);
NRT_STATUS nrt_load(const void *, size_t, int32_t start_nc, int32_t nc_count, nrt_model_t **);
NRT_STATUS nrt_load_collectives(const void *, size_t, int32_t start_nc, int32_t nc_count, uint32_t g_device_id,
                                uint32_t g_device_count, nrt_model_t **);
NRT_STATUS nrt_get_model_tensor_info(nrt_model_t *, nrt_tensor_info_array_t **);
NRT_STATUS nrt_free_model_tensor_info(nrt_tensor_info_array_t *);
NRT_STATUS nrt_allocate_tensor_set(nrt_tensor_set_t **);
NRT_STATUS nrt_add_tensor_to_tensor_set(nrt_tensor_set_t *, const char *, nrt_tensor_t *);
NRT_STATUS nrt_execute(nrt_model_t *, const nrt_tensor_set_t *, nrt_tensor_set_t *);
