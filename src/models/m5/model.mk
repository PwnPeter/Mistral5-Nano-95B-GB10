# Bespoke Mistral 5 (Nano & Flash — NemotronShortcut) SM121 CUDA backend build rules.
# Included from the root Makefile when ENABLE_M5=1.

M5_DIR    := src/models/m5
M5_BUILD  := $(BUILD_DIR)/models/m5
M5_INC    := -Isrc/core -I$(M5_DIR) -DSPARKLES_L2_SCOPED_HINT=1
M5_MK     := $(M5_DIR)/model.mk
M5_ENGINE := $(BUILD_DIR)/m5_engine

M5_DF_HEADERS := $(M5_DIR)/m5_df_linear.cuh $(M5_DIR)/m5_df_attention.cuh $(M5_DIR)/m5_df_kernels.cuh $(M5_DIR)/m5_df_q2.cuh

M5_HOST_HEADERS := $(M5_DIR)/m5_dflash2.h \
	src/core/sparkles_types.h \
	src/core/suffix_draft.h \
	src/core/screen_bound.h \
	src/core/vmm_page_sort.h \
	src/sparkles_json.h \
	$(M5_DIR)/m5_config.h \
	$(M5_DIR)/m5_graph_lru.h \
	$(M5_DIR)/m5_kernels.h \
	$(M5_DIR)/m5_pico12.cuh \
	$(M5_DIR)/m5_safetensors.h \
	$(M5_DIR)/m5_mtp.h \
	$(M5_DIR)/m5_vision.h \
	$(M5_DIR)/m5_engine_internal.h \
	$(M5_DIR)/m5_copy_suffix.h

M5_KERNEL_HEADERS := \
	src/core/sm121_primitives.cuh \
	src/core/screen_bound.h \
	$(M5_DIR)/m5_config.h \
	$(M5_DIR)/m5_kernels.h \
	$(M5_DIR)/m5_pico12.cuh \
	$(M5_DIR)/m5_common.cuh

M5_TOKENIZER_HEADERS := \
	src/core/sparkles_tokenizer.h \
	src/core/tool_name_guard.h \
	src/sparkles_json.h \
	$(M5_DIR)/m5_unicode_tables.h \
	$(M5_DIR)/m5_tokenizer.h

M5_ADAPTER_HEADERS := \
	$(M5_DIR)/m5_dflash2.h \
	$(M5_DIR)/m5_safetensors.h \
	src/sparkles_json.h \
	src/core/sparkles_types.h \
	src/core/sparkles_backend.h \
	src/core/sparkles_tokenizer.h \
	src/core/sparkles_registry.h \
	$(M5_DIR)/m5_config.h \
	$(M5_DIR)/m5_tokenizer.h \
	$(M5_DIR)/m5_vision.h \
	$(M5_DIR)/m5_backend.h

M5_VISION_HEADERS := \
	src/core/sm121_primitives.cuh \
	src/core/sparkles_image.h \
	$(M5_DIR)/m5_config.h \
	$(M5_DIR)/m5_kernels.h \
	$(M5_DIR)/m5_safetensors.h \
	$(M5_DIR)/m5_vision.h

M5_KERNEL_SRCS := \
	$(M5_DIR)/kernels_core.cu \
	$(M5_DIR)/kernels_gdp.cu \
	$(M5_DIR)/kernels_attn.cu \
	$(M5_DIR)/kernels_moe.cu \
	$(M5_DIR)/kernels_prefill.cu

M5_KERNEL_OBJS    := $(patsubst $(M5_DIR)/%.cu,$(M5_BUILD)/%.o,$(M5_KERNEL_SRCS))
M5_ENGINE_OBJS    := \
	$(M5_BUILD)/m5_config.o \
	$(M5_BUILD)/m5_loader.o \
	$(M5_BUILD)/m5_engine.o \
	$(M5_BUILD)/m5_mtp.o \
	$(M5_BUILD)/m5_dflash2.o \
	$(M5_BUILD)/m5_vision_cpu.o \
	$(M5_BUILD)/m5_vision.o \
	$(M5_KERNEL_OBJS)
M5_TOKENIZER_OBJS := $(M5_BUILD)/m5_tokenizer.o
M5_ADAPTER_OBJS   := $(M5_BUILD)/m5_backend.o

MODEL_BACKEND_OBJS  += $(M5_ENGINE_OBJS) $(M5_TOKENIZER_OBJS) $(M5_ADAPTER_OBJS)
MODEL_REGISTRY_DEPS += $(M5_DIR)/m5_backend.h
MODEL_REGISTRY_DEFS += -DSPARKLES_ENABLE_M5=1

$(M5_BUILD):
	@mkdir -p $(M5_BUILD)

$(M5_BUILD)/kernels_attn.o: $(M5_DIR)/m5_mqa_layout.h
$(M5_BUILD)/kernels_moe.o: $(M5_DIR)/m5_route_layout.h

$(M5_BUILD)/kernels_%.o: $(M5_DIR)/kernels_%.cu $(M5_KERNEL_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_config.o: $(M5_DIR)/m5_config.cpp $(M5_DIR)/m5_config.h src/sparkles_json.h Makefile $(M5_MK) | $(M5_BUILD)
	$(CXX) $(CXXFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_loader.o: $(M5_DIR)/m5_loader.cu $(M5_HOST_HEADERS) src/core/vmm_page_sort.h Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_engine.o: $(M5_DIR)/m5_engine.cu $(M5_HOST_HEADERS) $(M5_DIR)/m5_df_q2.cuh src/core/lm_head_q2.cuh src/core/lm_head_pca32.cuh src/core/screen_bound.h src/core/sm121_primitives.cuh Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_dflash2.o: $(M5_DIR)/m5_dflash2.cu $(M5_DF_HEADERS) $(M5_KERNEL_HEADERS) $(M5_HOST_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_mtp.o: $(M5_DIR)/m5_mtp.cu $(M5_DIR)/m5_common.cuh $(M5_HOST_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_vision_cpu.o: $(M5_DIR)/m5_vision_cpu.cpp $(M5_DIR)/m5_vision.h src/core/sparkles_image.h Makefile $(M5_MK) | $(M5_BUILD)
	$(CXX) $(CXXFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_vision.o: $(M5_DIR)/m5_vision.cu $(M5_VISION_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_tokenizer.o: $(M5_DIR)/m5_tokenizer.cpp $(M5_TOKENIZER_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(CXX) $(CXXFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/m5_backend.o: $(M5_DIR)/m5_backend.cpp $(M5_ADAPTER_HEADERS) Makefile $(M5_MK) | $(M5_BUILD)
	$(CXX) $(CXXFLAGS) $(M5_INC) -c $< -o $@

$(M5_BUILD)/main.o: $(M5_DIR)/main.cu $(M5_DIR)/m5_config.h $(M5_DIR)/m5_dflash2.h $(M5_DIR)/m5_safetensors.h $(M5_DIR)/m5_tokenizer.h src/core/batch_cases.h src/sparkles_json.h Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(M5_ENGINE): $(M5_ENGINE_OBJS) $(M5_TOKENIZER_OBJS) $(M5_BUILD)/main.o
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

M5_PARITY_HEADERS := tests/test_m5_df_linear.cuh tests/test_m5_df_attention.cuh \
    tests/test_m5_df_kernels.cuh tests/test_m5_df_vocab.cuh tests/test_m5_df_checkpoint.cuh \
    tests/test_m5_native_w3.cuh tests/bench_m5_native_shared.cuh \
    tests/test_m5_native_w4.cuh tests/test_m5_routed_w4.cuh tests/test_m5_df_body.cuh \
    tests/test_m5_tree_w4.cuh tests/test_m5_pixtral_w4.cuh tests/test_m5_causal.cuh tests/test_m5_wave6.cuh tests/test_m5_batched_w6.cuh tests/test_m5_wave7.cuh

$(M5_BUILD)/test_m5_parity.o: tests/test_m5_parity.cu $(M5_DF_HEADERS) $(M5_PARITY_HEADERS) $(M5_HOST_HEADERS) $(M5_DIR)/m5_tokenizer.h Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -c $< -o $@

$(BUILD_DIR)/test_m5_parity: $(M5_BUILD)/test_m5_parity.o $(M5_ENGINE_OBJS) $(M5_TOKENIZER_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

# Exercise the private GDP launcher at the actual Nano dimensions without
# adding test symbols or a synthetic mode to the production engine.
$(M5_BUILD)/test_m5_tree_gdp.o: tests/test_m5_tree_gdp_w4.cuh $(M5_DIR)/m5_engine.cu $(M5_HOST_HEADERS) $(M5_KERNEL_HEADERS) src/core/lm_head_q2.cuh src/core/lm_head_pca32.cuh Makefile $(M5_MK) | $(M5_BUILD)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) -x cu -c $< -o $@

$(BUILD_DIR)/test_m5_tree_gdp: $(M5_BUILD)/test_m5_tree_gdp.o $(filter-out $(M5_BUILD)/m5_engine.o,$(M5_ENGINE_OBJS)) $(M5_TOKENIZER_OBJS)
	$(NVCC) $(ARCH_FLAG) $^ -o $@ $(LDFLAGS)

# Wave 2: standalone GPU unit test for the DFlash-2 GQA split-K draft attention (vs CPU reference).
$(BUILD_DIR)/test_m5_dflash2_attn: tests/test_m5_dflash2_attn.cu $(M5_DIR)/m5_dflash2_kernels.cuh $(M5_HOST_HEADERS) Makefile $(M5_MK) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_m5_host: tests/test_m5_host.cpp src/core/screen_bound.h src/core/tool_name_guard.h src/core/vmm_page_sort.h $(M5_DIR)/m5_copy_suffix.h $(M5_DIR)/m5_graph_lru.h $(M5_DIR)/m5_route_layout.h $(M5_DIR)/m5_mqa_layout.h $(M5_DIR)/m5_engine_internal.h $(M5_DIR)/m5_dflash2.h $(M5_DIR)/m5_pico12.cuh $(M5_DIR)/m5_config.cpp $(M5_DIR)/m5_tokenizer.cpp $(M5_DIR)/m5_vision_cpu.cpp src/core/json_schema_grammar.cpp $(M5_DIR)/m5_config.h $(M5_DIR)/m5_tokenizer.h $(M5_DIR)/m5_vision.h $(M5_DIR)/m5_safetensors.h src/core/json_schema_grammar.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(M5_INC) tests/test_m5_host.cpp $(M5_DIR)/m5_config.cpp $(M5_DIR)/m5_tokenizer.cpp $(M5_DIR)/m5_vision_cpu.cpp src/core/json_schema_grammar.cpp -o $@

$(BUILD_DIR)/test_m5_df_q2: tests/test_m5_df_q2.cu $(M5_DF_HEADERS) $(M5_HOST_HEADERS) $(M5_KERNEL_HEADERS) src/core/lm_head_q2.cuh Makefile $(M5_MK) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(M5_INC) $< -o $@ $(LDFLAGS)
