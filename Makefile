SHELL := /usr/bin/env bash

ifneq ($(wildcard PROJECT),)
PROJECT_NAME := $(shell sed -n '/^[[:space:]]*[^#\[[:space:]]/p' PROJECT | head -1 | tr -d '[:space:]')
PROJECT_VERSION := $(shell sed -n '/^[[:space:]]*[^#\[[:space:]]/p' PROJECT | sed -n '2p' | tr -d '[:space:]')
else
PROJECT_NAME := molla
PROJECT_VERSION := $(shell sed -n 's/^version = "\([^"]*\)"/\1/p' crates/molla/Cargo.toml | head -1)
endif
ifeq ($(PROJECT_NAME),)
    $(error Error: PROJECT file not found or invalid)
endif

TOP_DIR := $(CURDIR)
DOCS_DIR ?= $(TOP_DIR)/docs
CARGO := cargo
BACKEND ?= x11
DISPLAY ?= :1
APP_PKG ?= molla-examples
APP_TARGET := -p $(APP_PKG)
# Host Vulkan ICD on NixOS, nixVulkan wrapper elsewhere.
NIXOS_VULKAN_ICD := $(wildcard /run/opengl-driver/share/vulkan/icd.d/*.json)
RUN_WITH ?= $(if $(NIXOS_VULKAN_ICD),,nixVulkan)
# NVIDIA shader disk cache for GPU recipes, separate from the shared user cache.
NV_SHADER_CACHE ?= $(TOP_DIR)/target/nv-shader-cache
export __GL_SHADER_DISK_CACHE_PATH ?= $(NV_SHADER_CACHE)
export __GL_SHADER_DISK_CACHE_SIZE ?= 8589934592
$(shell mkdir -p '$(NV_SHADER_CACHE)')
BENCH_ARGS ?=
TEST_ALL_ARGS ?=
PRIMITIVE_BENCH_PROFILE ?= release
SENSOR_BENCH ?= bench_scene_queries
SENSOR_BENCH_PKG ?= molla-sensors
LATENCY_BENCH ?= bench_sensor_latency
NVIDIA_SMI ?= nvidia-smi
FMT_ARGS ?=
CLIPPY_TARGET ?= --workspace --all-targets --all-features
PRIMITIVE_CPU_BASELINES := joint_control runtime_motor_models runtime_motor_coupling runtime_friction_contract runtime_capsule_manifold runtime_loop_compliance runtime_loop_controls runtime_loop_contacts runtime_loop_articulated_contacts runtime_rigid_fixed_loops runtime_scene runtime_tree runtime_mass runtime_limit_reactions runtime_softness loop_forces featherstone_polish_cpu featherstone_articulation_cpu contact_friction_modes runtime_multidof_limits runtime_d6_axis_certification rigid_singular_forces primitives_benchmark_process primitives_benchmark_settings
PRIMITIVE_GPU_BASELINES := featherstone_polish_gpu featherstone_multidof_gpu featherstone_motor_caps_gpu runtime_motor_models runtime_motor_coupling runtime_friction_contract runtime_capsule_manifold runtime_loop_compliance runtime_loop_controls runtime_loop_contacts runtime_loop_articulated_contacts runtime_rigid_fixed_loops contact_friction_modes_gpu featherstone_scalar_equality_gpu rigid_singular_forces
PRIMITIVE_CPU_BASELINES += runtime_rigid_axis_loops
PRIMITIVE_CPU_BASELINES += primitives_benchmark_contract
PRIMITIVE_CPU_BASELINES += runtime_mixed_drives
PRIMITIVE_CPU_BASELINES += runtime_locked_drive_chains
PRIMITIVE_GPU_BASELINES += runtime_locked_drive_chains
PRIMITIVE_CPU_BASELINES += runtime_locked_drive_planes
PRIMITIVE_GPU_BASELINES += runtime_locked_drive_planes
PRIMITIVE_GPU_BASELINES += runtime_mixed_drives
PRIMITIVE_GPU_BASELINES += runtime_rigid_axis_loops
PRIMITIVE_CPU_BASELINES += runtime_rigid_loop_drives
PRIMITIVE_GPU_BASELINES += runtime_rigid_loop_drives
PRIMITIVE_CPU_BASELINES += runtime_acceleration_drives
PRIMITIVE_GPU_BASELINES += runtime_acceleration_drives
PRIMITIVE_CPU_BASELINES += runtime_ball_drives
PRIMITIVE_GPU_BASELINES += runtime_ball_drives
PRIMITIVE_CPU_BASELINES += runtime_loop_brakes
PRIMITIVE_GPU_BASELINES += runtime_loop_brakes
PRIMITIVE_CPU_BASELINES += runtime_contact_sleep
PRIMITIVE_GPU_BASELINES += runtime_contact_sleep
PRIMITIVE_CPU_BASELINES += runtime_d6_singular_bounds
PRIMITIVE_GPU_BASELINES += runtime_d6_singular_bounds
PRIMITIVE_CPU_BASELINES += runtime_velocity_coupling
PRIMITIVE_GPU_BASELINES += runtime_velocity_coupling
PRIMITIVE_CPU_BASELINES += runtime_d6_angular_locks
PRIMITIVE_GPU_BASELINES += runtime_d6_angular_locks
PRIMITIVE_CPU_BASELINES += featherstone_disabled_joints
PRIMITIVE_GPU_BASELINES += featherstone_disabled_joints
PRIMITIVE_CPU_BASELINES += featherstone_mixed_distance
PRIMITIVE_GPU_BASELINES += featherstone_mixed_distance
PRIMITIVE_CPU_BASELINES += runtime_d6_angular_mass
PRIMITIVE_GPU_BASELINES += runtime_d6_angular_mass
PRIMITIVE_CPU_BASELINES += runtime_d6_hinge_antipodes
PRIMITIVE_GPU_BASELINES += runtime_d6_hinge_antipodes
PRIMITIVE_CPU_BASELINES += standalone_limit_precision
PRIMITIVE_GPU_BASELINES += standalone_limit_precision
PRIMITIVE_CPU_BASELINES += standalone_ball_limits
PRIMITIVE_GPU_BASELINES += standalone_ball_limits
PRIMITIVE_CPU_BASELINES += standalone_redundant_limits
PRIMITIVE_GPU_BASELINES += standalone_redundant_limits
PRIMITIVE_CPU_BASELINES += runtime_constraint_readout
PRIMITIVE_GPU_BASELINES += runtime_constraint_readout
PRIMITIVE_CPU_BASELINES += analysis_response_contract
PRIMITIVE_GPU_BASELINES += articulated_response_gpu
PRIMITIVE_CPU_BASELINES += runtime_density_mass
PRIMITIVE_GPU_BASELINES += runtime_density_mass

PRIMITIVE_CPU_LANES := test-primitives-baseline test-primitives-distance-cpu test-primitives-cone-cpu \
	test-primitives-reactions-cpu test-primitives-kinematic-motion-cpu test-primitives-breakage-cpu \
	test-primitives-friction-cpu test-primitives-coupled-constraints-cpu test-primitives-mixed-contacts-cpu \
	test-primitives-impact-oracle test-primitives-articulated-impact-cpu test-primitives-restitution-cpu \
	test-primitives-contact-geometry-cpu test-primitives-impact-identity test-primitives-dispatch-metrics test-primitives-loop-rows-cpu
PRIMITIVE_GPU_LANES := test-primitives-baseline-gpu test-primitives-runtime-gpu \
	test-primitives-distance-gpu test-primitives-distance-scale-gpu test-primitives-cone-gpu test-primitives-reactions-gpu \
	test-primitives-breakage-gpu test-primitives-kinematic-motion-gpu test-primitives-pose-precision-gpu \
	test-primitives-contact-pipeline-gpu test-primitives-impact-episodes-gpu test-primitives-impact-gpu \
	test-primitives-impact-response-gpu test-primitives-impact-position-gpu \
	test-primitives-impact-partition-gpu test-primitives-restitution-gpu test-primitives-dispatch-metrics-gpu test-primitives-multidof-feedback-gpu test-primitives-loop-rows-gpu test-primitives-loop-resources-gpu
TYPE ?= patch
PRIMITIVE_GPU_LANES += test-primitives-contact-activation-gpu
PRIMITIVE_CPU_LANES += test-primitives-softness-activation
PRIMITIVE_CPU_LANES += test-primitives-construction-cpu
PRIMITIVE_CPU_LANES += test-primitives-program-cache-cpu
PRIMITIVE_GPU_LANES += test-primitives-program-cache-gpu
PRIMITIVE_GPU_LANES += test-engine-adapter-gpu
HAS_REL := $(shell command -v git-rel 2>/dev/null)

# GPU test lane (see `test-gpu`): package P + test file T, extra args A.
P ?= molla-solvers
T ?= cpu_gpu_parity
GPU_FEATURES ?= gpu
REL := $(if $(RELEASE),--release,)

$(info ------------------------------------------)
$(info Project: $(PROJECT_NAME) v$(PROJECT_VERSION))
$(info Display: $(BACKEND) backend)
$(info ------------------------------------------)

.PHONY: build b compile c run r test t test-gpu test-sensors test-sensor-resources test-all check check-all fmt-files fmt-check clippy-check harden bench bench-sensors bench-sensors-latency sensor-bench-info clean docs release help h
.PHONY: test-primitives-baseline test-primitives-baseline-gpu test-primitives-runtime-gpu test-primitives-distance-cpu test-primitives-distance-gpu
.PHONY: test-primitives-cone-geometry-cpu test-primitives-cone-geometry-gpu
.PHONY: test-primitives-loop-rows-cpu test-primitives-loop-rows-gpu test-primitives-loop-resources-gpu
.PHONY: test-primitives-cone-cpu test-primitives-cone-gpu
.PHONY: test-primitives-reactions-cpu test-primitives-reactions-gpu
.PHONY: test-primitives-breakage-cpu test-primitives-breakage-gpu
.PHONY: test-primitives-friction-cpu test-primitives-friction-gpu test-primitives-contact-islands-gpu test-primitives-contact-response-gpu
.PHONY: test-primitives-contact-pipeline-gpu
.PHONY: test-primitives-contact-publication-gpu
.PHONY: test-primitives-runtime-contacts-gpu
.PHONY: test-primitives-contact-reactions-gpu
.PHONY: test-primitives-contact-breakage-gpu
.PHONY: test-primitives test-primitives-gpu test-primitives-contact-geometry-cpu test-primitives-impact-identity

build:
	@$(CARGO) build $(APP_TARGET)

b: build

compile:
	@$(CARGO) clean
	@$(MAKE) build

c: compile

run:
	@$(RUN_WITH) $(CARGO) run $(APP_TARGET)

r: run

.PHONY: test-attachments test-attachments-gpu
test-attachments:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test attachments'
	@$(MAKE) test APP_TARGET='-p molla-kernels --test attachments_shader'

test-attachments-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=attachments RELEASE=1 A='--nocapture --test-threads=1'

.PHONY: test-strand-cuts test-strands test-strands-gpu test-strands-dense-oracle
test-strand-cuts:
	@$(MAKE) test APP_TARGET='-p molla-geometry --test convex_cut --test cell_contact'

test-strands:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test strands --test strand_bundle --test strand_contacts --test strand_splinter'

test-strands-gpu:
	@$(MAKE) test APP_TARGET='-p molla-kernels --test strands_shader'
	@$(MAKE) test-gpu P=molla-solvers T=strands_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1 --skip dense_bundle_preview_tolerance'
	@$(MAKE) test-gpu P=molla-solvers T=strand_contacts GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=strand_splinter GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

test-strands-dense-oracle:
	@$(MAKE) test-gpu P=molla-solvers T=strands_gpu GPU_FEATURES=resource-counters RELEASE=1 A='dense_bundle_preview_tolerance --nocapture --test-threads=1'

test:
	@$(CARGO) test $(APP_TARGET)

.PHONY: test-airflow test-airflow-gpu test-airflow-refinement
test-airflow:
	@$(MAKE) test APP_TARGET='--release -p molla-solvers --test airflow'
	@$(MAKE) test APP_TARGET='--release -p molla-kernels --test airflow_shader'

test-airflow-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=airflow RELEASE=1 A='--nocapture --test-threads=1'
test-airflow-refinement:
	@$(MAKE) test-gpu P=molla-solvers T=airflow_refinement RELEASE=1 A='--nocapture --test-threads=1'

.PHONY: profile-airflow
profile-airflow:
	@$(RUN_WITH) $(CARGO) test --release -p molla-solvers --features resource-counters --lib airflow::gpu::tests::profile_air_kernels -- --ignored --nocapture --test-threads=1

.PHONY: test-rotorcraft test-rotorcraft-gpu
test-rotorcraft:
	@$(MAKE) test APP_TARGET='--release -p molla-solvers --test rotorcraft --test devices'
test-rotorcraft-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=rotorcraft RELEASE=1 A='--nocapture --test-threads=1'

.PHONY: test-ppf test-ppf-inputs test-ppf-gpu bench-ppf-gpu bench-ppf-replay
.PHONY: test-ppf-geometry
.PHONY: test-ppf-publication
.PHONY: test-ppf-materials test-ppf-materials-gpu bench-ppf-materials
.PHONY: test-ppf-material-solver-gpu bench-ppf-material-solver bench-ppf-material-replay
.PHONY: test-ppf-strain test-ppf-strain-gpu bench-ppf-strain
bench-ppf-strain:
	@$(MAKE) test-gpu P=molla-solvers T=barrier_materials_gpu GPU_FEATURES=resource-counters RELEASE=1 A='--nocapture --test-threads=1 resident_material_strain_resource_profile'

test-ppf-strain:
	@$(MAKE) test APP_TARGET='-p molla-math --test strain_limit'
	@$(MAKE) test APP_TARGET='-p molla-solvers --test barrier_strain'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features resource-counters --test constitutive_gpu shader_parses_and_validates'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features resource-counters --lib barrier_newton::materials::tests'

test-ppf-strain-gpu:
	@$(MAKE) test-gpu P=molla-kernels T=constitutive_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1 principal_strain'
	@$(MAKE) test-gpu P=molla-solvers T=barrier_strain GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

test-ppf-materials:
	@$(MAKE) test APP_TARGET='-p molla-storage --lib buffer::tests'
	@$(MAKE) test APP_TARGET='-p molla-sim --lib elastic_element_set'
	@$(MAKE) test APP_TARGET='-p molla-math --test constitutive'
	@$(MAKE) test APP_TARGET='-p molla-solvers --test barrier_materials'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features resource-counters --test constitutive_gpu shader_parses_and_validates'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features resource-counters --lib barrier_newton::materials::tests'

test-ppf-materials-gpu:
	@$(MAKE) test-gpu P=molla-kernels T=constitutive_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1 --skip resident_tangent_resource_profile'

test-ppf-material-solver-gpu:
	@$(RUN_WITH) $(CARGO) test -p molla-kernels --features resource-counters --lib barrier_newton::materials::gpu_tests -- --ignored --nocapture --test-threads=1
	@$(MAKE) test-gpu P=molla-solvers T=barrier_materials_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1 --skip resident_'

bench-ppf-material-solver:
	@$(MAKE) test-gpu P=molla-solvers T=barrier_materials_gpu GPU_FEATURES=resource-counters RELEASE=1 A='--nocapture --test-threads=1 resident_material_solver_resource_profile'

bench-ppf-material-replay:
	@test -x '$(PPF_BENCH_BINARY)' || { echo 'Set PPF_BENCH_BINARY to a release material-solver test binary'; exit 1; }
	@$(RUN_WITH) '$(PPF_BENCH_BINARY)' --ignored --nocapture --test-threads=1 resident_material_solver_resource_profile

bench-ppf-materials:
	@$(MAKE) test-gpu P=molla-kernels T=constitutive_gpu GPU_FEATURES=resource-counters RELEASE=1 A='--nocapture --test-threads=1 resident_tangent_resource_profile'

test-ppf-publication:
	@$(RUN_WITH) $(CARGO) test -p molla-kernels --features resource-counters --lib barrier_newton::publication_tests -- --ignored --nocapture --test-threads=1
	@$(MAKE) test-gpu P=molla-solvers T=barrier_publication_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

test-ppf-geometry:
	@$(RUN_WITH) $(CARGO) test -p molla-kernels --features resource-counters --lib barrier_newton::geometry::tests -- --ignored --nocapture --test-threads=1
	@$(MAKE) test-gpu P=molla-geometry T=lbvh_resident_gpu GPU_FEATURES=gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=barrier_geometry_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

test-ppf:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test barrier_contact --test barrier_fail_examples --test barrier_self_contact --test barrier_engine --test barrier_tet_strain --test barrier_abd --test barrier_friction --test barrier_geometry_cpu --test barrier_publication_cpu --test barrier_materials --test barrier_model_terms --test barrier_flat_sheet --test barrier_precondition --test barrier_shells --test barrier_model_friction --test barrier_travel --test barrier_converge --test barrier_loads --test barrier_air'

test-ppf-inputs:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features resource-counters --lib barrier_newton::validation::tests'

test-ppf-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=barrier_newton_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=barrier_shells A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=barrier_model_friction A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=barrier_loads A='--nocapture --test-threads=1'

bench-ppf-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=barrier_resources_gpu GPU_FEATURES=resource-counters RELEASE=1 A='--nocapture --test-threads=1'

bench-ppf-replay:
	@test -x '$(PPF_BENCH_BINARY)' || { echo 'Set PPF_BENCH_BINARY to a release resource-profile test binary'; exit 1; }
	@$(RUN_WITH) '$(PPF_BENCH_BINARY)' --ignored --nocapture --test-threads=1

t: test

test-primitives:
	@set -e; for lane in $(PRIMITIVE_CPU_LANES); do $(MAKE) -j1 $$lane; done

test-primitives-gpu:
	@set -e; for lane in $(PRIMITIVE_GPU_LANES); do $(MAKE) -j1 $$lane; done

.PHONY: test-featherstone-shapes-gpu
test-featherstone-shapes-gpu:
	@$(RUN_WITH) $(CARGO) test --release -p molla-kernels --features gpu --lib featherstone::joint_shape_tests -- --ignored --nocapture --test-threads=1
	@$(MAKE) test-gpu P=molla-solvers T=featherstone_joint_shape_gpu A='--test-threads=1 --skip one_ball_among_revolutes_matches_cpu'

.PHONY: test-primitives-program-cache-cpu test-primitives-program-cache-gpu
test-primitives-program-cache-cpu:
	@$(MAKE) test APP_TARGET='-p molla-compute --features gpu --lib'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --lib featherstone::scratch_tests -- --nocapture'

test-primitives-program-cache-gpu:
	@$(RUN_WITH) $(CARGO) test -p molla-compute --features gpu --lib engine::tests::gpu_program_cache -- --ignored --nocapture --test-threads=1

.PHONY: test-engine-adapter-gpu
test-engine-adapter-gpu:
	@$(RUN_WITH) $(CARGO) test -p molla-compute --features gpu --lib engine::loss_tests:: -- --include-ignored --nocapture --test-threads=1

test-primitives-contact-geometry-cpu:
	@$(MAKE) test APP_TARGET='-p molla-geometry --lib -- --nocapture'

test-primitives-impact-identity:
	@$(MAKE) test APP_TARGET='-p molla-solvers --features gpu --lib impact_episodes_gpu::tests -- --nocapture'

# Tests of known gaps in the GPU solvers, skipped by name.
GPU_GAPS := gpu_slipping_drive_leaves_a_stronger_motor_its_speed gpu_limited_motor_speeds_both_shafts_up_and_does_not_overshoot \
	cones_along_an_edge_find_the_direction_of_the_processor_on_device \
	round_bodies_over_a_step_move_as_on_the_processor

# GPU tests need a real wgpu adapter (see RUN_WITH) and are
# #[ignore]-marked. Pick the package P and test file T; pass extra args
# via A and add RELEASE=1 for perf lanes:
#   make test-gpu                                  # CPU/GPU parity lane
#   make test-gpu P=molla-geometry T=gjk_gpu A=--nocapture
#   make test-gpu P=molla-fem T=fem_ns_gpu RELEASE=1 A='--skip gpu_ns_perf...'
test-gpu:
	@GAPS='$(GPU_GAPS)' T='$(T)' bash scripts/test-gpu.sh $(RUN_WITH) $(CARGO) test $(REL) -p $(P) --features $(GPU_FEATURES) --test $(T) -- --ignored $(A)

# Every ignored test of the workspace, discovered from the test binaries, one process each;
# results in target/ignored/results.tsv. Options in scripts/test-ignored.sh:
#   make test-ignored                              # build, list and run all, resumable
#   make test-ignored MODE=run BUDGET=840          # one slice of the remaining tests
#   make test-ignored CRATES=molla-geometry TIMEOUTS='molla-solvers/airflow=1200'
.PHONY: test-ignored
test-ignored:
	@CARGO='$(CARGO)' RUN_WITH='$(RUN_WITH)' RELEASE='$(RELEASE)' bash scripts/test-ignored.sh

.PHONY: test-soil-gpu
.PHONY: test-soil-sort test-soil-feedback

.PHONY: debug-soil-construction
SOIL_CONSTRUCTION_TEST_BINARY ?=
SOIL_CONSTRUCTION_DEBUG_DIR ?=
debug-soil-construction:
	@test -n '$(SOIL_CONSTRUCTION_TEST_BINARY)' -a -x '$(SOIL_CONSTRUCTION_TEST_BINARY)' || { echo 'Set SOIL_CONSTRUCTION_TEST_BINARY to a precompiled kernel test executable'; exit 2; }
	@test -n '$(SOIL_CONSTRUCTION_DEBUG_DIR)' -a ! -e '$(SOIL_CONSTRUCTION_DEBUG_DIR)' || { echo 'Set SOIL_CONSTRUCTION_DEBUG_DIR to a new directory'; exit 2; }
	@mkdir -p '$(SOIL_CONSTRUCTION_DEBUG_DIR)'
	@sha256sum '$(SOIL_CONSTRUCTION_TEST_BINARY)' > '$(SOIL_CONSTRUCTION_DEBUG_DIR)/executable-sha256.txt'
	@$(RUN_WITH) timeout --foreground --kill-after=5s 45s gdb -nx -q -batch -ex 'set pagination off' -ex 'set confirm off' -ex 'set debuginfod enabled off' -ex 'set logging file $(SOIL_CONSTRUCTION_DEBUG_DIR)/backtrace.log' -ex 'set logging enabled on' -ex run -ex 'thread apply all bt 20' -ex 'info sharedlibrary' -ex quit --args '$(SOIL_CONSTRUCTION_TEST_BINARY)' featherstone::construction_tests::six_joint_phase_pipeline_construction --ignored --nocapture --test-threads=1

.PHONY: test-soil-pipeline-cache test-soil-pipeline-cache-engine test-soil-pipeline-cache-machine
.PHONY: test-soil-joint-types
.PHONY: test-soil-joint-types-paired
test-soil-joint-types-paired:
	@test '$(SOIL_PAIRED_TYPES_ARM)' = reference -o '$(SOIL_PAIRED_TYPES_ARM)' = candidate || { echo 'Set SOIL_PAIRED_TYPES_ARM=reference or candidate'; exit 2; }
	@test -n '$(SOIL_PAIRED_TYPES_OUTPUT)' -a ! -e '$(SOIL_PAIRED_TYPES_OUTPUT)' || { echo 'Set a fresh SOIL_PAIRED_TYPES_OUTPUT file'; exit 2; }
	@$(CARGO) test --release -p molla-kernels --features gpu,resource-counters --lib paired_joint_type_profile_retains_low_rates_and_guards --no-run
	@SOIL_PAIRED_TYPES_ARM='$(SOIL_PAIRED_TYPES_ARM)' SOIL_PAIRED_TYPES_OUTPUT='$(SOIL_PAIRED_TYPES_OUTPUT)' timeout --kill-after=5s 90s $(RUN_WITH) $(CARGO) test --release -p molla-kernels --features gpu,resource-counters --lib paired_joint_type_profile_retains_low_rates_and_guards -- --ignored --nocapture --test-threads=1

test-soil-joint-types:
	@$(CARGO) test --release -p molla-kernels --features gpu,resource-counters --lib featherstone::joint_types:: --no-run
	@timeout --kill-after=5s 90s $(RUN_WITH) $(CARGO) test --release -p molla-kernels --features gpu,resource-counters --lib featherstone::joint_types:: -- --include-ignored --nocapture --test-threads=1

test-soil-pipeline-cache:
	@$(MAKE) test-soil-pipeline-cache-engine
	@$(MAKE) test-soil-pipeline-cache-machine

test-soil-pipeline-cache-engine:
	@$(CARGO) test --release -p molla-compute --features gpu --lib pipeline_cache:: --no-run
	@timeout --kill-after=5s 90s $(RUN_WITH) $(CARGO) test --release -p molla-compute --features gpu --lib pipeline_cache:: -- --include-ignored --nocapture --test-threads=1

test-soil-pipeline-cache-machine:
	@$(CARGO) test --release -p molla-kernels --features gpu,resource-counters --lib featherstone::pipeline_cache_tests:: --no-run
	@timeout --kill-after=5s 90s $(RUN_WITH) $(CARGO) test --release -p molla-kernels --features gpu,resource-counters --lib featherstone::pipeline_cache_tests:: -- --ignored --nocapture --test-threads=1

.PHONY: test-soil-machine-rounding
SOIL_MACHINE_ROUNDING_FILTER ?= featherstone::rounding_tests::local_position_rounding
test-soil-machine-rounding:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-kernels --features gpu --lib $(SOIL_MACHINE_ROUNDING_FILTER) -- --ignored --nocapture --test-threads=1

.PHONY: test-soil-fem-feedback
SOIL_FEM_FEEDBACK_ARGS ?= --skip benchmark
test-soil-fem-feedback:
	@$(MAKE) test-gpu P=molla-kernels T=soil_fem_feedback_gpu GPU_FEATURES='gpu,resource-counters' A='$(SOIL_FEM_FEEDBACK_ARGS) --nocapture --test-threads=1'

test-soil-feedback:
	@$(MAKE) test-soil-fem-feedback

test-soil-sort:
	@$(MAKE) test-gpu P=molla-compute-primitives T=radix_sort_gpu GPU_FEATURES='gpu,resource-counters' A='--skip benchmark --nocapture --test-threads=1'

test-soil-gpu:
	@case "$(PHASE)" in \
	  S03) $(MAKE) test-soil-feedback ;; \
	  *) echo 'Implemented GPU lanes: PHASE=S03 (focused increments, not full-plan acceptance)'; exit 2 ;; \
	esac

.PHONY: test-soil-terrain-queries test-soil-terrain-queries-gpu
test-soil-terrain-queries:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu,resource-counters --release --lib soil_terrain_query_layout_and_source -- --nocapture'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu,resource-counters --release --test soil_terrain_queries_gpu --no-run'

test-soil-terrain-queries-gpu: test-soil-terrain-queries
	@$(RUN_WITH) timeout --kill-after=5s 90s $(CARGO) test -p molla-kernels --features gpu,resource-counters --release --test soil_terrain_queries_gpu -- --ignored --nocapture --test-threads=1

.PHONY: test-soil-machine-lazy-anchors
test-soil-machine-lazy-anchors:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib lazy_body_anchors_source_contract -- --nocapture'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib lazy_body_anchors_match_exact_state_and_f64_kinematics -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-machine-lazy-anchors-cost
test-soil-machine-lazy-anchors-cost:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib lazy_body_anchors --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib lazy_body_anchors_paired_tractor_drift_cost -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-lazy-drift-runtime
test-soil-lazy-drift-runtime:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features lazy-paired-drift --release --lib lazy_body_anchors -- --nocapture'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features lazy-paired-drift --release --lib paired_lazy_drift_public_runtime_preserves_rates_and_guards -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-paired-native-sum
test-soil-paired-native-sum:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_sum --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_sum_matches_exact_state_and_f64_kinematics -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-paired-native-sum-cost
test-soil-paired-native-sum-cost:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_sum_tractor_drift_cost --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_sum_tractor_drift_cost -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-paired-native-position-cost
test-soil-paired-native-position-cost:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_position_sum_tractor_drift_cost --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_position_sum_tractor_drift_cost -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-paired-native-geometry-cost
test-soil-paired-native-geometry-cost:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_geometry_sum_tractor_drift_cost --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_geometry_sum_tractor_drift_cost -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-native-geometry-oracle
test-soil-native-geometry-oracle:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_geometry_matches_exact_state_and_f64_kinematics --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_geometry_matches_exact_state_and_f64_kinematics -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-native-geometry-runtime
test-soil-native-geometry-runtime:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features native-geometry-drift --release --lib native_geometry -- --nocapture'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features native-geometry-drift --release --lib paired_native_geometry_rejects_missing_device_feature -- --ignored --nocapture --test-threads=1'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features native-geometry-drift --release --lib paired_native_geometry_public_runtime_preserves_rates_and_guards -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-native-geometry-acceleration
test-soil-native-geometry-acceleration:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_geometry_tractor_acceleration_cost --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib paired_native_geometry_tractor_acceleration_cost -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-acceleration-oracle
test-soil-acceleration-oracle:
	@test -n "$$MOLLA_ACCELERATION_ORACLE_CAPTURE" || { echo 'Set absolute frozen capture directory'; exit 2; }
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib acceleration_mass_oracle_solve_contract -- --nocapture'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib acceleration_capture_obeys_f64_mass_response -- --ignored --nocapture'

.PHONY: test-soil-acceleration-balance
test-soil-acceleration-balance:
	@test -n "$$MOLLA_ACCELERATION_ORACLE_CAPTURE" || { echo 'Set absolute frozen capture directory'; exit 2; }
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib acceleration_balance_oracle_contract -- --nocapture'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib acceleration_capture_obeys_absolute_f64_balance -- --ignored --nocapture'

.PHONY: test-soil-acceleration-operator
test-soil-acceleration-operator:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib paired_zero_bias_native_geometry_acceleration_operator --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib paired_zero_bias_native_geometry_acceleration_operator -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-acceleration-operator-oracle
test-soil-acceleration-operator-oracle:
	@test -n "$$MOLLA_ACCELERATION_ORACLE_CAPTURE" || { echo 'Set absolute frozen capture directory'; exit 2; }
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib acceleration_capture_obeys_f64_full_operator -- --ignored --nocapture'

.PHONY: test-soil-mass-predictor
test-soil-mass-predictor:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu,resource-counters --release --lib retained_mass_predictor_gpu_contract --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu,resource-counters --release --lib retained_mass_predictor_gpu_contract -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-bias-chain
test-soil-bias-chain:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu,resource-counters --release --lib retained_bias_mass_chain_gpu_contract --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu,resource-counters --release --lib retained_bias_mass_chain_gpu_contract -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-precise-operator-chain
test-soil-precise-operator-chain:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu,resource-counters --release --lib retained_precise_operator_chain_gpu_contract --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu,resource-counters --release --lib retained_precise_operator_chain_gpu_contract -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-generalized-prediction
test-soil-generalized-prediction:
	@$(MAKE) test APP_TARGET='-p molla-solvers --features gpu,resource-counters --release --lib generalized_prediction_gpu_physical_contract --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-solvers --features gpu,resource-counters --release --lib generalized_prediction_gpu_physical_contract -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-native-prediction-drift
test-soil-native-prediction-drift:
	@$(MAKE) test APP_TARGET='-p molla-solvers --features gpu,resource-counters,native-geometry-drift --release --lib native_prediction_drift_gpu_contract --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-solvers --features gpu,resource-counters,native-geometry-drift --release --lib native_prediction_drift_gpu_contract -- --ignored --nocapture --test-threads=1'

comma := ,
ifeq ($(CASE)/$(MODE),smoke/baseline)
else
endif

test-primitives-baseline:
	@$(MAKE) test APP_TARGET='-p molla-solvers $(foreach lane,$(PRIMITIVE_CPU_BASELINES),--test $(lane))'

.PHONY: test-primitives-softness-activation
test-primitives-softness-activation:
	@$(MAKE) test APP_TARGET='-p molla-sim --test runtime_softness_activation'

.PHONY: test-primitives-distance-scale-gpu
test-primitives-distance-scale-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib rigid_world::gpu::scale_tests -- --ignored --nocapture --test-threads=1

PRIMITIVE_DISTANCE_HZ ?= 60
.PHONY: test-primitives-distance-ten-second-cpu test-primitives-distance-ten-second-gpu
test-primitives-distance-ten-second-cpu:
	@PRIMITIVE_DISTANCE_HZ=$(PRIMITIVE_DISTANCE_HZ) timeout --kill-after=10s 120s $(CARGO) test $(REL) -p molla-solvers --test runtime_distance_contract cpu_distance_length_mass_scales_and_analytic_reactions -- --exact --nocapture

test-primitives-distance-ten-second-gpu:
	@PRIMITIVE_DISTANCE_HZ=$(PRIMITIVE_DISTANCE_HZ) timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --test runtime_distance_contract gpu_distance_length_mass_scales_and_analytic_reactions -- --exact --ignored --nocapture --test-threads=1

test-primitives-baseline-gpu:
	@set -e; for lane in $(PRIMITIVE_GPU_BASELINES); do \
		$(MAKE) test-gpu P=molla-solvers T=$$lane A='--nocapture --test-threads=1'; \
	done

test-primitives-runtime-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_primitives_contract_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

test-primitives-loop-rows-gpu:
	@$(MAKE) test-gpu P=molla-kernels T=compliant_loop_rows_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-kernels T=quaternion_fk_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-kernels T=featherstone_mass_inverse_gpu A='--nocapture --test-threads=1'

test-primitives-loop-resources-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_loop_compliance GPU_FEATURES=resource-counters A='--nocapture --test-threads=1 --exact gpu_compliant_loop_numeric_edits_keep_device_resources_retained'

test-primitives-loop-rows-cpu:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --lib compliant_loop_rows::tests -- --nocapture'

test-primitives-distance-cpu:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test runtime_distance --test runtime_distance_sleep --test runtime_distance_contract --test runtime_com_roots -- --nocapture'

test-primitives-distance-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_distance_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_distance_sleep GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_distance_contract GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_com_roots GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

test-primitives-cone-geometry-cpu:
	@$(MAKE) test APP_TARGET='-p molla-sim --test spherical_cone --test runtime_cone_configuration -- --nocapture'
	@$(MAKE) test APP_TARGET='-p molla-solvers --test runtime_cone_capability -- --nocapture'

test-primitives-cone-geometry-gpu:
	@$(MAKE) test-gpu P=molla-kernels T=cone_geometry_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_cone_capability A='--nocapture --test-threads=1'

test-primitives-cone-cpu: test-primitives-cone-geometry-cpu
	@$(MAKE) test APP_TARGET='-p molla-solvers --test runtime_cone_limits --test runtime_ball_loop --test cone_precision -- --nocapture'

test-primitives-cone-gpu: test-primitives-cone-geometry-gpu
	@$(MAKE) test-gpu P=molla-solvers T=runtime_cone_limits A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_ball_loop GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

PRIMITIVE_CONE_HZ ?= 60
.PHONY: test-primitives-cone-ten-second-cpu test-primitives-cone-ten-second-gpu
test-primitives-cone-ten-second-cpu:
	@PRIMITIVE_CONE_HZ=$(PRIMITIVE_CONE_HZ) timeout --kill-after=10s 120s $(CARGO) test $(REL) -p molla-solvers --test runtime_cone_limits cpu_cone_pendulum_is_bounded_for_ten_seconds -- --exact --nocapture

test-primitives-cone-ten-second-gpu:
	@PRIMITIVE_CONE_HZ=$(PRIMITIVE_CONE_HZ) timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --test runtime_cone_limits gpu_cone_pendulum_is_bounded_for_ten_seconds -- --exact --ignored --nocapture --test-threads=1

test-primitives-reactions-cpu:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test reaction_wrenches --test reaction_boundary_acceleration --test runtime_joint_reactions --test runtime_body_control_wrenches --test runtime_kinematic_reactions --test rnea_inverse_dynamics --test runtime_tree -- --nocapture'

.PHONY: test-primitives-kinematic-motion-cpu
test-primitives-kinematic-motion-cpu:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test runtime_kinematic_reactions --test runtime_kinematic_constraints -- --nocapture'

.PHONY: test-primitives-kinematic-motion-gpu
.PHONY: test-primitives-pose-precision-gpu
test-primitives-pose-precision-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=kinematic_motion_gpu GPU_FEATURES=resource-counters A='zero_coordinate --nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_pose_precision_gpu A='--nocapture --test-threads=1'

test-primitives-kinematic-motion-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=kinematic_motion_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_kinematic_reactions A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_kinematic_constraints A='--nocapture --test-threads=1'

.PHONY: test-primitives-restitution-cpu test-primitives-impact-oracle test-primitives-articulated-impact-cpu
test-primitives-articulated-impact-cpu:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test articulated_impact -- --nocapture'

test-primitives-restitution-cpu:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test runtime_restitution -- --nocapture'

.PHONY: test-primitives-restitution-gpu
test-primitives-restitution-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_restitution_gpu A='--nocapture --test-threads=1'

test-primitives-impact-oracle:
	@$(MAKE) test APP_TARGET='-p molla-solvers --lib impact_constraints::tests -- --nocapture'

.PHONY: test-primitives-impact-gpu
test-primitives-impact-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib impact_constraints_gpu::tests -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-impact-response-gpu
test-primitives-impact-response-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib contact_response_gpu::impact_tests -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-impact-position-gpu
test-primitives-impact-position-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib contact_response_gpu::position_tests -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-impact-partition-gpu
test-primitives-impact-partition-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib contact_response_gpu::partition_tests -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-impact-episodes-gpu
test-primitives-impact-episodes-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib impact_episodes_gpu::tests -- --ignored --nocapture --test-threads=1

test-primitives-friction-cpu:
	@$(MAKE) test APP_TARGET='-p molla-geometry --test contact_materials -- --nocapture'
	@$(MAKE) test APP_TARGET='-p molla-solvers --lib contact_friction -- --nocapture'
	@$(MAKE) test APP_TARGET='-p molla-solvers --test runtime_friction --test featherstone_contacts --test track_forces -- --nocapture'

test-primitives-friction-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib coulomb_disk_gpu::tests -- --ignored --nocapture --test-threads=1

PRIMITIVE_FRICTION_HZ ?= 60
PRIMITIVE_FRICTION_TIMEOUT ?= $(if $(filter 240,$(PRIMITIVE_FRICTION_HZ)),240,120)
.PHONY: test-primitives-friction-ten-second-cpu test-primitives-friction-ten-second-gpu
test-primitives-friction-ten-second-cpu:
	@test "$(PRIMITIVE_FRICTION_TIMEOUT)" -gt 0
	@PRIMITIVE_FRICTION_HZ=$(PRIMITIVE_FRICTION_HZ) timeout --kill-after=10s "$(PRIMITIVE_FRICTION_TIMEOUT)" $(CARGO) test $(REL) -p molla-solvers --test runtime_friction_contract loaded_static_friction_holds_ten_seconds_at_three_step_sizes -- --exact --nocapture

test-primitives-friction-ten-second-gpu:
	@test "$(PRIMITIVE_FRICTION_TIMEOUT)" -gt 0
	@echo "static hold hz=$(PRIMITIVE_FRICTION_HZ) wall_budget_seconds=$(PRIMITIVE_FRICTION_TIMEOUT)"
	@PRIMITIVE_FRICTION_HZ=$(PRIMITIVE_FRICTION_HZ) timeout --kill-after=10s "$(PRIMITIVE_FRICTION_TIMEOUT)" $(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --test runtime_friction_contract gpu_loaded_static_friction_holds_ten_seconds_at_three_step_sizes -- --exact --ignored --nocapture --test-threads=1

.PHONY: test-primitives-coupled-constraints-cpu
test-primitives-coupled-constraints-cpu:
	@$(MAKE) test APP_TARGET='-p molla-solvers --lib coupled_constraints -- --nocapture'
	@$(MAKE) test APP_TARGET='-p molla-solvers --lib constraint_allocation -- --nocapture'

.PHONY: test-primitives-coupled-response-gpu
test-primitives-coupled-response-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib contact_response_gpu::coupled_tests -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-contact-activation-gpu
test-primitives-contact-activation-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib rigid_contact_activation_gpu::tests -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-mixed-contacts-gpu
test-primitives-mixed-contacts-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_mixed_contacts_gpu A='--nocapture --test-threads=1'

.PHONY: test-primitives-mixed-contacts-cpu
test-primitives-mixed-contacts-cpu:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test runtime_mixed_contacts_cpu -- --nocapture'

.PHONY: test-primitives-mixed-drives-cpu test-primitives-mixed-drives-gpu
test-primitives-mixed-drives-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_mixed_drives --test runtime_locked_drive_chains -- --nocapture

test-primitives-mixed-drives-gpu:
	@timeout --kill-after=10s 180s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_mixed_drives -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-locked-drives-gpu
test-primitives-locked-drives-gpu:
	@timeout --kill-after=10s 180s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_locked_drive_chains -- --ignored --nocapture --test-threads=1

test-primitives-contact-islands-gpu:
	@$(MAKE) test-gpu P=molla-compute-primitives T=radix_sort_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=contact_islands_gpu A='--nocapture --test-threads=1'

test-primitives-contact-response-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib contact_response_gpu::tests -- --ignored --nocapture --test-threads=1

test-primitives-contact-publication-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib contact_publication_gpu::tests -- --ignored --nocapture --test-threads=1

test-primitives-runtime-contacts-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_contacts_gpu A='--nocapture --test-threads=1'

test-primitives-contact-reactions-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_contact_reactions_gpu A='--nocapture --test-threads=1'
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features $(GPU_FEATURES) --lib rigid_world::gpu::tests -- --ignored --nocapture --test-threads=1

test-primitives-contact-breakage-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_contact_breakage_gpu A='--nocapture --test-threads=1'

.PHONY: test-primitives-dispatch-metrics test-primitives-dispatch-metrics-gpu
test-primitives-dispatch-metrics:
	@$(MAKE) test APP_TARGET='-p molla-core --features gpu-metrics --lib'

test-primitives-dispatch-metrics-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_dispatch_metrics_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

.PHONY: test-primitives-multidof-feedback-gpu
test-primitives-multidof-feedback-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_multidof_feedback_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_multidof_limits A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_d6_axis_certification A='--nocapture --test-threads=1'

test-primitives-contact-pipeline-gpu:
	@$(MAKE) test-gpu P=molla-geometry T=lbvh_resident_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-geometry T=shape_bounds_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-geometry T=narrow_resident_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-geometry T=gjk_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-geometry T=gpu_narrow_phase A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-geometry T=broadphase_lbvh_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=barrier_newton_gpu A='lbvh_ --nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=normal_contact_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=featherstone_drift_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-primitives-friction-gpu
	@$(MAKE) test-gpu P=molla-solvers T=convex_island_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-primitives-coupled-response-gpu
	@$(MAKE) test-primitives-mixed-contacts-gpu
	@$(MAKE) test-primitives-contact-islands-gpu
	@$(MAKE) test-primitives-contact-response-gpu
	@$(MAKE) test-primitives-contact-publication-gpu
	@$(MAKE) test-primitives-runtime-contacts-gpu
	@$(MAKE) test-primitives-contact-reactions-gpu
	@$(MAKE) test-primitives-contact-breakage-gpu

test-primitives-breakage-cpu:
	@$(MAKE) test APP_TARGET='-p molla-sim --test runtime_break_configuration -- --nocapture'
	@$(MAKE) test APP_TARGET='-p molla-solvers --test runtime_break_detachment --test runtime_joint_breakage -- --nocapture'

test-primitives-breakage-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_break_detachment GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_joint_breakage_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

test-primitives-reactions-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=runtime_body_control_wrenches A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=reaction_wrenches_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'
	@$(MAKE) test-primitives-boundary-reactions-gpu
	@$(MAKE) test-gpu P=molla-solvers T=runtime_reactions_gpu GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_kinematic_reactions A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=articulation_gpu A='gpu_rnea_ --nocapture --test-threads=1'

.PHONY: test-primitives-boundary-reactions-gpu
test-primitives-boundary-reactions-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=reaction_boundary_acceleration GPU_FEATURES=resource-counters A='--nocapture --test-threads=1'

# --- A1 rigid engine ---
PRIMITIVE_CPU_LANES += test-primitives-rigid-engine-cpu
PRIMITIVE_GPU_LANES += test-primitives-rigid-engine-gpu

.PHONY: test-primitives-rigid-engine-cpu test-primitives-rigid-engine-gpu
test-primitives-rigid-engine-cpu:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test world_api --test equality_unified --test equality_joint_mimic --test integrator_energy --test featherstone_damping --test runtime_model_solver --test armature --test featherstone_stop_momentum --test featherstone_islands -- --nocapture'
	@$(MAKE) test APP_TARGET='-p molla-sim --test runtime_import -- --nocapture'

test-primitives-rigid-engine-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=featherstone_gpu_parity A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=xpbd_gpu_parity A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=xpbd_equality_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=xpbd_gap_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=xpbd_load_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=xpbd_spin_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=xpbd_forces_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=featherstone_feedback_gpu A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=featherstone_stop_momentum A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=armature A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=featherstone_damping A='--nocapture --test-threads=1'
	@$(MAKE) test-gpu P=molla-solvers T=runtime_model_solver A='--nocapture --test-threads=1'

test-sensors:
	@$(MAKE) test APP_TARGET='-p molla-compute --features gpu --lib'
	@$(MAKE) test APP_TARGET='-p molla-geometry --no-default-features --lib mesh_bvh::tests'
	@$(MAKE) test APP_TARGET='-p molla-geometry --features gpu --lib validation_tests'
	@$(MAKE) test APP_TARGET='-p molla-sensors --no-default-features'
	@$(MAKE) test APP_TARGET='-p molla-sensors --features gpu --lib'
	@$(MAKE) test APP_TARGET='-p molla-sensors --features gpu --test sensor_allocation_gpu'
	@$(MAKE) test APP_TARGET='-p molla-sensors --features gpu --test sensor_large_coordinates_gpu'
	@$(MAKE) test APP_TARGET='-p molla --no-default-features --test sensor_api'
	@$(MAKE) test APP_TARGET='-p molla --features gpu --test sensor_api'
	@$(MAKE) test-gpu P=molla T=sensor_physics_gpu A='--test-threads=1'
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-sensors --features gpu --tests -- --ignored --test-threads=1
	@$(MAKE) test-sensor-resources

# Warm-frame GPU object retention and heap-allocation attribution (wgpu counters).
test-sensor-resources:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-sensors --features resource-counters --test sensor_resource_retention_gpu -- --ignored --test-threads=1 $(A)

test-all:
	@$(RUN_WITH) $(CARGO) test --workspace --all-targets $(TEST_ALL_ARGS)

check:
	@$(CARGO) check $(APP_TARGET)

check-all:
	@$(CARGO) check --workspace --all-targets

fmt-files:
	@test -n "$(FILES)" || { echo 'Set FILES to the Rust files to format'; exit 1; }
	@rustfmt --edition 2024 $(FMT_ARGS) $(FILES)

fmt-check:
	@$(CARGO) fmt --all -- --check

clippy-check:
	@$(CARGO) clippy $(CLIPPY_TARGET) --keep-going -- -D warnings

.PHONY: check-primitives-shader-wiring
check-primitives-shader-wiring:
	@$(CARGO) run -p molla-solvers --features gpu --example check_primitives_shaders

.PHONY: check-primitives-gpu-wiring
check-primitives-gpu-wiring:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) run -p molla-solvers --features gpu --example prepare_primitives_gpu

.PHONY: check-primitives-gpu-step-wiring
check-primitives-gpu-step-wiring:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) run -p molla-solvers --features gpu --example prepare_primitives_gpu -- --step

.PHONY: test-primitives-singular-wiring-cpu test-primitives-singular-wiring-gpu test-primitives-chart-wiring-cpu test-primitives-chart-wiring-gpu test-primitives-velocity-wiring-cpu test-primitives-velocity-wiring-gpu
test-primitives-singular-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_singular_bounds cpu_active_phase_interval_at_both_xyz_poles -- --exact --nocapture

test-primitives-singular-wiring-gpu:
	@set -e; for pole in negative positive; do $(MAKE) -j1 test-primitives-singular-pole-gpu PRIMITIVE_XYZ_POLE=$$pole; done

PRIMITIVE_XYZ_POLE ?= positive
.PHONY: test-primitives-singular-pole-cpu test-primitives-singular-pole-gpu
test-primitives-singular-pole-cpu:
	@PRIMITIVE_XYZ_POLE=$(PRIMITIVE_XYZ_POLE) timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_singular_bounds cpu_active_phase_interval_at_both_xyz_poles -- --exact --nocapture

test-primitives-singular-pole-gpu:
	@PRIMITIVE_XYZ_POLE=$(PRIMITIVE_XYZ_POLE) timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_singular_bounds gpu_active_phase_interval_matches_cpu_at_both_xyz_poles -- --exact --ignored --nocapture

test-primitives-chart-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_singular_bounds cpu_free_d6_motion_crosses_both_xyz_poles_without_false_stops -- --exact --nocapture

test-primitives-chart-wiring-gpu:
	@set -e; for pole in negative positive; do $(MAKE) -j1 test-primitives-chart-pole-gpu PRIMITIVE_XYZ_POLE=$$pole; done

.PHONY: test-primitives-chart-pole-cpu test-primitives-chart-pole-gpu
test-primitives-chart-pole-cpu:
	@PRIMITIVE_XYZ_POLE=$(PRIMITIVE_XYZ_POLE) timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_singular_bounds cpu_free_d6_motion_crosses_both_xyz_poles_without_false_stops -- --exact --nocapture

test-primitives-chart-pole-gpu:
	@PRIMITIVE_XYZ_POLE=$(PRIMITIVE_XYZ_POLE) timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_singular_bounds gpu_free_d6_motion_crosses_both_xyz_poles_without_false_stops -- --exact --ignored --nocapture

.PHONY: test-primitives-angular-lock-wiring-cpu test-primitives-angular-lock-wiring-gpu
test-primitives-angular-lock-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_locks --test featherstone_mixed_distance -- --nocapture

test-primitives-angular-lock-wiring-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_locks --test featherstone_mixed_distance -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-disabled-wiring-cpu test-primitives-disabled-wiring-gpu
.PHONY: test-primitives-angular-mass-wiring-cpu test-primitives-angular-mass-wiring-gpu
test-primitives-angular-mass-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass -- --nocapture

test-primitives-angular-mass-wiring-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass -- --ignored --nocapture --test-threads=1 --skip bounded_hinges --skip regular_points --skip phase_intervals

.PHONY: test-primitives-angular-bound-wiring-cpu test-primitives-angular-bound-wiring-gpu
test-primitives-angular-bound-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass bounded_hinges -- --nocapture

test-primitives-angular-bound-wiring-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass bounded_hinges -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-angular-regular-wiring-cpu test-primitives-angular-regular-wiring-gpu
.PHONY: test-primitives-angular-regular-standalone-cpu test-primitives-angular-regular-standalone-gpu
.PHONY: test-primitives-d6-activation-cpu test-primitives-d6-interval-standalone-cpu test-primitives-d6-interval-standalone-gpu test-primitives-d6-interval-runtime-cpu test-primitives-d6-interval-runtime-gpu
test-primitives-d6-activation-cpu:
	@$(CARGO) test -p molla-sim --lib joint_control::coupled_stop_tests -- --nocapture

test-primitives-d6-interval-standalone-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass cpu_standalone_regular_intervals_and_caps -- --nocapture

test-primitives-d6-interval-standalone-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass gpu_standalone_regular_intervals_and_caps -- --ignored --nocapture --test-threads=1

test-primitives-d6-interval-runtime-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass cpu_runtime_regular_intervals_and_caps -- --nocapture

test-primitives-d6-interval-runtime-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass gpu_runtime_regular_intervals_and_caps -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-angular-phase-standalone-cpu test-primitives-angular-phase-standalone-gpu
test-primitives-angular-phase-standalone-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass cpu_standalone_phase_intervals -- --nocapture

test-primitives-angular-phase-standalone-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass gpu_standalone_phase_intervals -- --ignored --nocapture --test-threads=1

test-primitives-angular-regular-standalone-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass cpu_standalone_regular_points -- --nocapture

test-primitives-angular-regular-standalone-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass gpu_standalone_regular_points -- --ignored --nocapture --test-threads=1

test-primitives-angular-regular-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass regular_points -- --nocapture

test-primitives-angular-regular-wiring-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass regular_points -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-angular-narrow-wiring-cpu test-primitives-angular-narrow-wiring-gpu
test-primitives-angular-narrow-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass narrow_intervals -- --nocapture

test-primitives-angular-narrow-wiring-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass narrow_intervals -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-limit-reference-cpu test-primitives-angular-narrow-standalone-cpu test-primitives-angular-narrow-standalone-gpu
.PHONY: test-primitives-scalar-precision-cpu test-primitives-scalar-precision-gpu
.PHONY: test-primitives-d6-point-publication-cpu test-primitives-d6-point-publication-gpu
.PHONY: test-primitives-pitch-pole-cpu test-primitives-pitch-pole-gpu
.PHONY: test-primitives-radial-precision-cpu test-primitives-radial-precision-gpu
.PHONY: test-primitives-distance-activation-cpu
test-primitives-distance-activation-cpu:
	@$(CARGO) test -p molla-sim --lib joint_control::coupled_stop_tests::distance_activation -- --nocapture

.PHONY: test-primitives-ball-point-publication-cpu test-primitives-ball-point-publication-gpu
.PHONY: test-primitives-ball-angular-cpu test-primitives-ball-angular-gpu
.PHONY: test-primitives-redundant-limits-cpu test-primitives-redundant-limits-gpu
.PHONY: test-primitives-redundant-raw-gpu
test-primitives-redundant-raw-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_redundant_limits gpu_redundant_ -- --ignored --nocapture --test-threads=1
.PHONY: test-primitives-redundant-runtime-cpu test-primitives-redundant-runtime-gpu
test-primitives-redundant-runtime-cpu:
	@$(CARGO) test -p molla-solvers --lib distance_constraints::tests::equality_gap_resolves_arithmetic_noise_without_erasing_motion -- --exact --nocapture
	@timeout --kill-after=10s 300s $(CARGO) test -p molla-solvers --test standalone_redundant_limits cpu_runtime_ -- --nocapture --test-threads=1

test-primitives-redundant-runtime-gpu:
	@timeout --kill-after=10s 300s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_redundant_limits gpu_runtime_ -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-redundant-runtime-mobile-gpu
.PHONY: test-primitives-redundant-runtime-hold-gpu
.PHONY: test-primitives-redundant-runtime-rollback-gpu
test-primitives-redundant-runtime-rollback-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_redundant_limits gpu_runtime_incompatible_radial_point_and_zero_caps_fail_without_advancing -- --exact --ignored --nocapture --test-threads=1

test-primitives-redundant-runtime-hold-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_redundant_limits gpu_runtime_redundant_points_and_zero_caps_hold_under_load -- --exact --ignored --nocapture --test-threads=1

test-primitives-redundant-runtime-mobile-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_redundant_limits gpu_runtime_redundant_points_and_caps_preserve_permitted_physical_motion -- --exact --ignored --nocapture --test-threads=1

.PHONY: test-primitives-radial-cap-stages-gpu
.PHONY: test-primitives-frame-reference-cpu
.PHONY: test-primitives-frame-reference-gpu
.PHONY: test-primitives-all-axis-sustained-cpu test-primitives-all-axis-sustained-gpu
.PHONY: test-primitives-boundary-radial-cpu test-primitives-boundary-radial-gpu
test-primitives-boundary-radial-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_boundary_radial_caps -- --nocapture

test-primitives-boundary-radial-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_boundary_radial_caps -- --ignored --nocapture --test-threads=1
test-primitives-all-axis-sustained-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_axis_certification -- --nocapture

test-primitives-all-axis-sustained-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_axis_certification -- --ignored --nocapture --test-threads=1
test-primitives-frame-reference-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --lib paired_fk_chains_retain_frames_after_model_upload_edits -- --ignored --nocapture --test-threads=1
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --lib distance_rows_read_retained_rotations_and_gaps -- --ignored --nocapture --test-threads=1
test-primitives-frame-reference-cpu:
	@$(CARGO) test -p molla-sim --features gpu --lib joint_frame_reference -- --nocapture

test-primitives-radial-cap-stages-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --lib radial_point_zero_cap_first_step_stages -- --ignored --nocapture --test-threads=1

test-primitives-redundant-limits-cpu:
	@timeout --kill-after=10s 300s $(CARGO) test -p molla-solvers --test standalone_redundant_limits -- --nocapture

test-primitives-redundant-limits-gpu:
	@timeout --kill-after=10s 300s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_redundant_limits -- --ignored --nocapture --test-threads=1

test-primitives-ball-angular-cpu:
	@$(CARGO) test -p molla-sim --lib joint_control::coupled_stop_tests::ball_activation -- --nocapture
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test standalone_ball_limits -- --nocapture

test-primitives-ball-angular-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_ball_limits -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-quaternion-motion-cpu test-primitives-quaternion-motion-gpu
test-primitives-quaternion-motion-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test standalone_limit_precision cpu_quaternion_kinds -- --nocapture

test-primitives-quaternion-motion-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_limit_precision gpu_quaternion_kinds -- --ignored --nocapture --test-threads=1

test-primitives-ball-point-publication-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test standalone_limit_precision cpu_ball_points_publish -- --nocapture

test-primitives-ball-point-publication-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_limit_precision gpu_ball_points_publish -- --ignored --nocapture --test-threads=1

test-primitives-radial-precision-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test featherstone_mixed_distance -- --nocapture

test-primitives-radial-precision-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test featherstone_mixed_distance -- --ignored --nocapture --test-threads=1

test-primitives-pitch-pole-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass near_pole_pitch -- --nocapture

test-primitives-pitch-pole-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass near_pole_pitch -- --ignored --nocapture --test-threads=1

test-primitives-d6-point-publication-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test standalone_limit_precision cpu_d6_points_publish -- --nocapture

test-primitives-d6-point-publication-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_limit_precision gpu_d6_points_publish -- --ignored --nocapture --test-threads=1

test-primitives-scalar-precision-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test standalone_limit_precision -- --nocapture

test-primitives-scalar-precision-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_limit_precision -- --ignored --nocapture --test-threads=1

test-primitives-limit-reference-cpu:
	@$(CARGO) test -p molla-sim --lib joint_limit_reference::tests -- --nocapture
	@$(CARGO) test -p molla-sim --features gpu --lib model::tests::joint_limit_references -- --nocapture

test-primitives-angular-narrow-standalone-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass gpu_standalone_narrow_hinges -- --ignored --nocapture --test-threads=1

test-primitives-angular-narrow-standalone-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass cpu_standalone_narrow_hinges -- --nocapture

.PHONY: test-primitives-angular-phase-wiring-cpu test-primitives-angular-phase-wiring-gpu
test-primitives-angular-phase-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_angular_mass phase_intervals -- --nocapture

test-primitives-angular-phase-wiring-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_angular_mass phase_intervals -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-hinge-antipode-wiring-cpu test-primitives-hinge-antipode-wiring-gpu
test-primitives-hinge-antipode-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --lib joint_angles::tests::finite_pair_twist -- --nocapture
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_hinge_antipodes -- --nocapture

test-primitives-hinge-antipode-wiring-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_hinge_antipodes -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-hinge-antipode-standalone-cpu test-primitives-hinge-antipode-standalone-gpu
test-primitives-hinge-antipode-standalone-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_d6_hinge_antipodes cpu_standalone -- --nocapture

test-primitives-hinge-antipode-standalone-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_hinge_antipodes gpu_standalone -- --ignored --nocapture --test-threads=1

.PHONY: test-primitives-hinge-antipode-compensated-gpu
test-primitives-hinge-antipode-compensated-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_d6_hinge_antipodes gpu_standalone_compensated -- --ignored --nocapture --test-threads=1

test-primitives-disabled-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test featherstone_disabled_joints -- --nocapture

test-primitives-disabled-wiring-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test featherstone_disabled_joints -- --ignored --nocapture --test-threads=1

test-primitives-velocity-wiring-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_velocity_coupling cpu_strongly_coupled_velocity_drives_match_bounded_implicit_oracle -- --exact --nocapture

test-primitives-velocity-wiring-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_velocity_coupling gpu_strongly_coupled_velocity_drives_match_bounded_implicit_oracle -- --exact --ignored --nocapture

.PHONY: test-primitives-velocity-sustained-cpu test-primitives-velocity-sustained-gpu
test-primitives-velocity-sustained-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_velocity_coupling cpu_coupled_velocity_drives_preserve_one_second_motion_and_control_edits -- --exact --nocapture

test-primitives-velocity-sustained-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_velocity_coupling gpu_coupled_velocity_drives_preserve_one_second_motion_and_control_edits -- --exact --ignored --nocapture

.PHONY: test-primitives-velocity-raw-gpu
test-primitives-velocity-raw-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_velocity_coupling gpu_raw_coupled_roots_work_without_coordinate_compensation -- --exact --ignored --nocapture

PRIMITIVE_MOTOR_FEEDBACK ?= stable
.PHONY: test-primitives-motor-coupling-cpu test-primitives-motor-coupling-gpu test-primitives-motor-feedback-gpu
.PHONY: test-primitives-locked-drive-planes-cpu test-primitives-locked-drive-planes-gpu
test-primitives-locked-drive-planes-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_locked_drive_planes -- --nocapture

test-primitives-locked-drive-planes-gpu:
	@timeout --kill-after=10s 180s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_locked_drive_planes -- --ignored --nocapture --test-threads=1

test-primitives-motor-coupling-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test runtime_motor_coupling -- --nocapture

test-primitives-motor-coupling-gpu:
	@set -e; for feedback in explicit stable; do $(MAKE) -j1 test-primitives-motor-feedback-gpu PRIMITIVE_MOTOR_FEEDBACK=$$feedback; done

test-primitives-motor-feedback-gpu:
	@PRIMITIVE_MOTOR_FEEDBACK=$(PRIMITIVE_MOTOR_FEEDBACK) timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test runtime_motor_coupling gpu_coupled_motor_models_match_two_body_inverse_mass -- --exact --ignored --nocapture

harden:
	@git diff --check
	@$(MAKE) fmt-check
	@$(CARGO) check --workspace --no-default-features
	@$(CARGO) test --workspace --no-default-features $(TEST_ALL_ARGS)
	@$(MAKE) clippy-check
	@$(RUN_WITH) $(CARGO) test --workspace --all-targets --all-features $(TEST_ALL_ARGS)

bench:
	@$(RUN_WITH) $(CARGO) bench $(BENCH_ARGS)

.PHONY: bench-primitives test-primitives-benchmark-smoke
.PHONY: test-primitives-construction-cpu
test-primitives-construction-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-sim --test runtime_builder --test runtime -- --nocapture
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test primitives_benchmark_fixtures -- --nocapture

bench-primitives:
	@$(RUN_WITH) $(CARGO) bench -p molla-solvers --features resource-counters --bench runtime_primitives --profile $(PRIMITIVE_BENCH_PROFILE) -- $(A)

test-primitives-benchmark-smoke:
	@$(RUN_WITH) $(CARGO) test $(REL) -p molla-solvers --features resource-counters --bench runtime_primitives -- --smoke $(A)

.PHONY: example-primitives example-primitives-gpu
example-primitives:
	@$(RUN_WITH) $(CARGO) run -p molla-solvers --example runtime_primitives -- $(A)

example-primitives-gpu:
	@$(RUN_WITH) $(CARGO) run -p molla-solvers --features gpu --example runtime_primitives -- --gpu $(A)

bench-sensors:
	@$(RUN_WITH) $(CARGO) bench -p $(SENSOR_BENCH_PKG) --features gpu --bench $(SENSOR_BENCH) -- $(A)

sensor-bench-info:
	@$(CARGO) --version
	@rustc --version
	@uname -srmo
	@git rev-parse HEAD
	@printf 'Dirty/untracked entries: '; git status --porcelain | wc -l
	@printf 'Crate source/manifests fingerprint: '; find crates -type f \( -name '*.rs' -o -name '*.wgsl' -o -name Cargo.toml \) -print0 | sort -z | xargs -0 sha256sum | sha256sum
	@sha256sum Cargo.toml Cargo.lock Makefile flake.nix flake.lock
	@if test -r /proc/driver/nvidia/version; then cat /proc/driver/nvidia/version; fi
	@printf 'NVIDIA telemetry command: %s\n' '$(NVIDIA_SMI)'
	@if command -v nvidia-smi >/dev/null; then $(NVIDIA_SMI) --query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total --format=csv; fi

bench-sensors-latency: sensor-bench-info
	@$(MAKE) bench-sensors SENSOR_BENCH=$(LATENCY_BENCH) A='$(A)'

docs:
	@command -v mdbook >/dev/null 2>&1 || { echo "mdbook is not installed. Please install it first."; exit 1; }
	@mdbook build $(TOP_DIR)/book --dest-dir $(DOCS_DIR)

release:
	@if [ -z "$(HAS_REL)" ]; then \
		echo "git-rel is not installed. Please install it first."; \
		exit 1; \
	fi
	@if [ -z "$(TYPE)" ]; then \
		echo "Release type not specified. Use 'make release TYPE=[patch|minor|major|m.m.p]'"; \
		exit 1; \
	fi
	@git rel $(TYPE)

clean:
	@$(CARGO) clean

# Granular media (crates/molla-granular). GPU lanes use the system Vulkan ICD
# when it exists and fall back to RUN_WITH; extra args go in A.
#   make test-granular-gpu A=free_fall
#   make record-example NAME=sand_pour
#   make verify-granular-video V=target/examples/sand_pour.mp4
GRANULAR_ICD ?= /run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json
GRANULAR_RUN ?= $(if $(wildcard $(GRANULAR_ICD)),env VK_ICD_FILENAMES=$(GRANULAR_ICD) LD_LIBRARY_PATH=$$LD_LIBRARY_PATH:/run/opengl-driver/lib,$(RUN_WITH))
GRANULAR_VIDEO_DIR ?= target/granular
.PHONY: test-granular test-granular-gpu test-granular-repose test-granular-collapse test-granular-silo test-granular-bodies test-granular-wheel test-granular-footprint test-granular-cohesion test-granular-rest test-granular-sparse test-granular-field test-granular-agarwal test-granular-coupling test-granular-mirror test-granular-ground test-granular-ground-gpu test-granular-tight test-granular-worked bench-granular capture-sand-mound capture-sand-stamp verify-granular-video
test-granular:
	@$(CARGO) test -p molla-granular $(A)

test-granular-gpu:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --lib -- --ignored --nocapture --test-threads=1 $(A)
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test gpu -- --ignored --nocapture --test-threads=1 $(A)

test-granular-repose:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test repose -- --ignored --nocapture --test-threads=1 $(A)

test-granular-collapse:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test collapse -- --ignored --nocapture --test-threads=1 $(A)

test-granular-silo:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test silo -- --ignored --skip repeats_and_capacity --nocapture --test-threads=1 $(A)

test-granular-bodies:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test bodies -- --ignored --nocapture --test-threads=1 $(A)

test-granular-wheel:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test wheel -- --ignored --nocapture --test-threads=1 $(A)

test-granular-footprint:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test footprint -- --ignored --nocapture --test-threads=1 $(A)

test-granular-cohesion:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test cohesion -- --ignored --nocapture --test-threads=1 $(A)

test-granular-rest:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test rest -- --ignored --nocapture --test-threads=1 $(A)

test-granular-sparse:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test sparse -- --ignored --nocapture --test-threads=1 $(A)

test-granular-field:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test field -- --ignored --nocapture --test-threads=1 $(A)

# Each GPU run (tests named run_* in tests/agarwal.rs) takes GPU_LOCK on its
# own under a 900 s timeout and stores its values in a directory named by the
# hash of the binary that ran it. Runs the same binary already stored are
# skipped, a failed run prints the GPU's compute processes and the rest go on,
# and the checks of tests/agarwal_check.rs then read the stored runs back.
AGARWAL_BIN = $(CARGO) test --release -p molla-granular --no-run --message-format=json --test
test-granular-agarwal:
	@mkdir -p '$(dir $(GPU_LOCK))'
	@set -e; bin=$$($(AGARWAL_BIN) agarwal | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' | tail -1); \
	check=$$($(AGARWAL_BIN) agarwal_check | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' | tail -1); \
	test -x "$$bin"; test -x "$$check"; \
	key=$$(sha256sum "$$bin" | cut -c1-16); \
	export AGARWAL_STORE='$(or $(CARGO_TARGET_DIR),$(TOP_DIR)/target)/tmp/agarwal/'"$$key"; \
	mkdir -p "$$AGARWAL_STORE"; \
	missing=; \
	for t in $$($$bin --ignored --list | sed -n 's/^\(run_[a-z0-9_]*\): test$$/\1/p'); do \
		if [ -s "$$AGARWAL_STORE/$$t.txt" ]; then echo "$$t: stored by binary $$key"; continue; fi; \
		flock '$(GPU_LOCK)' timeout 900 $(GRANULAR_RUN) $$bin --ignored --exact --nocapture $$t || { \
			echo "$$t: exit $$? at $$(date +%T), GPU compute processes:"; \
			nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader 2>/dev/null || true; \
			missing="$$missing $$t"; }; \
	done; \
	if [ -n "$$missing" ]; then echo "not stored:$$missing; make test-granular-agarwal again reruns only these"; exit 1; fi; \
	failed=0; \
	for t in $$($$check --ignored --list | sed -n 's/^\([a-z0-9_]*\): test$$/\1/p'); do \
		$$check --ignored --exact --nocapture $$t || failed=1; \
	done; \
	exit $$failed

test-granular-coupling:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-solvers --features gpu --test granular_coupling -- --ignored --nocapture --test-threads=1 $(A)

test-granular-mirror:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test mirror -- --ignored --nocapture --test-threads=1 $(A)

# Ground that is grains only near a disturber, on the host solver: rest and
# waking (living), and the border under a growing load (A=plate, minutes).
test-granular-ground:
	@$(CARGO) test --release -p molla-granular --test ground_living -- --include-ignored --nocapture --test-threads=4 $(A)
	@$(CARGO) test --release -p molla-granular --test ground_border -- --include-ignored --nocapture --test-threads=1 $(A)

# Columns that become grains near a tool and columns again: on the reference solver and on the card.
test-granular-worked:
	@$(CARGO) test --release -p molla-granular --test worked -- --include-ignored --nocapture $(A)
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test worked_card -- --ignored --nocapture --test-threads=1 $(A)

# Tools that let no sand through: on the reference solver, and grain by grain against it on the card.
test-granular-tight:
	@$(CARGO) test --release -p molla-granular --test tight -- --nocapture $(A)
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test tight_card -- --ignored --nocapture --test-threads=1 $(A)

test-granular-ground-gpu:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test ground_card -- --ignored --nocapture --test-threads=1 $(A)

bench-granular:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_bench -- $(A)

capture-sand-mound:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_mound -- $(GRANULAR_VIDEO_DIR)/sand_mound.mp4

capture-sand-stamp:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_stamp -- $(GRANULAR_VIDEO_DIR)/sand_stamp.mp4

verify-granular-video:
	@test -n "$(V)" || { echo "usage: make verify-granular-video V=path.mp4"; exit 2; }
	@ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames,avg_frame_rate,bit_rate -show_entries format=duration -of default=nw=1 "$(V)"
	@out="$(dir $(V))frames/$(basename $(notdir $(V)))"; mkdir -p "$$out"; \
	dur=$$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$(V)"); \
	for f in 0.05 0.25 0.5 0.75 0.95; do \
		t=$$(awk -v d="$$dur" -v f="$$f" 'BEGIN { printf "%.2f", d * f }'); \
		ffmpeg -v error -y -ss "$$t" -i "$(V)" -frames:v 1 "$$out/t$$t.png"; \
	done; ls "$$out"

help:
	@echo
	@echo "Usage: make [target]"
	@echo
	@echo "Available targets:"
	@echo "  build        Build $(APP_PKG)"
	@echo "  compile      Clean and rebuild"
	@echo "  run          Run $(APP_PKG) ($(BACKEND) backend, $(RUN_WITH) wrapper)"
	@echo "  test         Test $(APP_PKG)"
	@echo "  test-gpu     Run a GPU test lane via $(RUN_WITH) (P= T= A= RELEASE=)"
	@echo "  test-primitives-baseline Run the existing rigid primitive CPU regressions"
	@echo "  test-primitives-baseline-gpu Run existing GPU primitives and scalar equality regressions"
	@echo "  test-primitives-runtime-gpu Run live GPU runtime and retained-resource regressions"
	@echo "  test-primitives-distance-scale-gpu Check 1000 articulated bodies, stages and one-second parity"
	@echo "  test-primitives-distance-ten-second-cpu/gpu 40 scale cases for 10s (PRIMITIVE_DISTANCE_HZ=60/120/240)"
	@echo "  test-primitives-cone-ten-second-cpu/gpu Active impacts and energy for 10s (PRIMITIVE_CONE_HZ=60/120/240)"
	@echo "  test-primitives-friction-ten-second-cpu/gpu Four loaded static-hold cases for 10s (PRIMITIVE_FRICTION_HZ=60/120/240; wall budget 120/120/240s)"
	@echo "  test-primitives-rigid-engine-cpu RigidWorld entry points, equality table, energy, damping and islands"
	@echo "  test-primitives-rigid-engine-gpu Articulated and XPBD GPU parity, feedback, stops, armature and damping"
	@echo "  example-primitives Run public CPU primitive examples (A=case)"
	@echo "  example-primitives-gpu Run public GPU primitive examples (A=case)"
	@echo "  test-sensors Run sensor host, feature and explicit GPU regression lanes"
	@echo "  test-all     Run the full workspace all-target test suite"
	@echo "  check        Check $(APP_PKG)"
	@echo "  check-all    Check the full workspace all-target suite"
	@echo "  examples-list List every example (TOPIC=)"
	@echo "  example      Run one example: its app window, or a live playback of a scene (NAME= ARGS=)"
	@echo "  verify-example / verify-examples Headless checks of one example (NAME=) or all (TOPIC=)"
	@echo "  record-example / record-examples Headless 1080p video of one example (NAME= SECONDS=) or all"
	@echo "  fmt-files    Format explicit Rust paths (FILES= FMT_ARGS=--check)"
	@echo "  fmt-check    Check formatting across the workspace"
	@echo "  clippy-check Run strict all-target/all-feature workspace clippy"
	@echo "  check-primitives-shader-wiring Parse/validate primitive WGSL on CPU"
	@echo "  check-primitives-gpu-wiring    Prepare GPU worlds, no physics frames (120s limit)"
	@echo "  check-primitives-gpu-step-wiring Compare three one-frame CPU/GPU fixtures (120s limit)"
	@echo "  test-primitives-singular-wiring-cpu/gpu Check both active XYZ pole rows (GPU 120s per original pole)"
	@echo "  test-primitives-singular-pole-cpu/gpu Isolated original pole (PRIMITIVE_XYZ_POLE=positive/negative; 120s)"
	@echo "  test-primitives-chart-wiring-cpu/gpu Cross both XYZ poles and stop at pitch bounds over 1s (GPU 120s per pole)"
	@echo "  test-primitives-chart-pole-cpu/gpu One-second original pole trajectory (PRIMITIVE_XYZ_POLE=positive/negative; 120s)"
	@echo "  test-primitives-angular-lock-wiring-cpu/gpu Mixed Euler locks and physical tangent rates (120s limit each)"
	@echo "  test-primitives-angular-mass-wiring-cpu/gpu Full-inertia angular locks and reactions (120s limit each)"
	@echo "  test-primitives-angular-bound-wiring-cpu/gpu Finite hinge stops and small-step reactions (120s limit each)"
	@echo "  test-primitives-angular-regular-wiring-cpu/gpu Principal/alternate XYZ point reactions (120s limit each)"
	@echo "  test-primitives-angular-regular-standalone-cpu/gpu Raw principal/alternate XYZ acceleration oracle (120s limit each)"
	@echo "  test-primitives-d6-activation-cpu Structural points versus coupled bounds/caps"
	@echo "  test-primitives-d6-interval-standalone-cpu/gpu All-axis narrow regular interval/cap response (120s limit each)"
	@echo "  test-primitives-d6-interval-runtime-cpu/gpu Public runtime interval/cap reaction oracle (120s limit each)"
	@echo "  test-primitives-angular-phase-standalone-cpu/gpu Raw narrow singular-phase acceleration oracle (120s limit each)"
	@echo "  test-primitives-angular-narrow-wiring-cpu/gpu Sub-f32 interval metadata and reactions (120s limit each)"
	@echo "  test-primitives-limit-reference-cpu Authored bound references and refresh/resize checks"
	@echo "  test-primitives-angular-narrow-standalone-cpu/gpu Raw sub-f32 hinge acceleration oracle (120s limit each)"
	@echo "  test-primitives-scalar-precision-cpu/gpu Raw sub-f32 prismatic/revolute interval oracle (120s limit each)"
	@echo "  test-primitives-d6-point-publication-cpu/gpu Authored fixed D6 state and bound-edit residues (120s limit each)"
	@echo "  test-primitives-pitch-pole-cpu/gpu Raw/runtime narrow pitch bounds near both poles (120s limit each)"
	@echo "  test-primitives-radial-precision-cpu/gpu Coupled radial bounds, retained motion and independent inertia (120s limit each)"
	@echo "  test-primitives-distance-activation-cpu Authored radial/cap coupled-row activation"
	@echo "  test-primitives-ball-point-publication-cpu/gpu Authored fixed Ball rotations and bound-edit residues (120s limit each)"
	@echo "  test-primitives-ball-angular-cpu/gpu Raw/runtime Ball partial-limit/cap response and reactions (120s limit each)"
	@echo "  test-primitives-redundant-limits-cpu/gpu Loaded redundant Ball/D6/radial points and zero caps (120s limit each)"
	@echo "  test-primitives-redundant-raw-gpu Raw loaded hold and permitted-motion regressions only (120s limit)"
	@echo "  test-primitives-redundant-runtime-cpu/gpu Public redundant points/caps, permitted motion and reactions (120s limit each)"
	@echo "  test-primitives-redundant-runtime-mobile-gpu Public permitted-motion redundant rows (120s limit)"
	@echo "  test-primitives-redundant-runtime-hold-gpu Public sustained redundant rows and reaction gates (120s limit)"
	@echo "  test-primitives-redundant-runtime-rollback-gpu Incompatible radial/cap rejection without partial state (120s limit)"
	@echo "  test-primitives-radial-cap-stages-gpu Isolated runtime FK refresh and radial/cap device regression (120s limit)"
	@echo "  test-primitives-frame-reference-cpu Authored frame tails, mutation, dimensions and zero-joint metadata"
	@echo "  test-primitives-frame-reference-gpu Paired mixed/fixed chains and authored frame upload edits (120s limit)"
	@echo "  test-primitives-all-axis-sustained-cpu/gpu 144 all-axis modes, COM/tensor mass sweep, 1-second motion (120s limit)"
	@echo "  test-primitives-boundary-radial-cpu/gpu Fixed/kinematic boundary poses, radial/Cartesian caps and independent motion (120s limit)"
	@echo "  test-primitives-quaternion-motion-cpu/gpu Retained Ball/Distance/Free/D6 motion without reseeding (120s limit each)"
	@echo "  test-primitives-angular-phase-wiring-cpu/gpu Singular phase/wrapped-pole reactions (120s limit each)"
	@echo "  test-primitives-hinge-antipode-wiring-cpu/gpu Finite hinge cut-locus recovery (120s limit each)"
	@echo "  test-primitives-hinge-antipode-standalone-cpu/gpu Raw finite hinge mass response (120s limit each)"
	@echo "  test-primitives-hinge-antipode-compensated-gpu Raw retained-coordinate hinge response (120s limit)"
	@echo "  test-primitives-disabled-wiring-cpu/gpu Disabled relative motion and child-load transmission (120s limit each)"
	@echo "  test-primitives-velocity-wiring-cpu/gpu Check strongly coupled velocity drives (120s limit each)"
	@echo "  test-primitives-velocity-sustained-cpu/gpu One-second Ball/D6/Free coupled drives and live control edits (120s)"
	@echo "  test-primitives-velocity-raw-gpu Raw coupled roots with coordinate compensation disabled (120s)"
	@echo "  test-primitives-motor-coupling-cpu/gpu Loaded mixed-model hinge/slider chains (GPU 120s per feedback mode)"
	@echo "  test-primitives-motor-feedback-gpu One original feedback mode (PRIMITIVE_MOTOR_FEEDBACK=explicit/stable)"
	@echo "  test-primitives-mixed-drives-cpu/gpu Simultaneous linear/angular drives, active friction, COM/tensor and edits (CPU120s/GPU180s)"
	@echo "  test-primitives-locked-drives-gpu 48 coupled Ball/D6 partial-lock chains, all axes/frames and CPU parity (180s)"
	@echo "  test-primitives-locked-drive-planes-cpu/gpu 24 noncoaxial two-free-axis chains, initial mobility oracle and hot controls (GPU180s)"
	@echo "  harden       Run diff whitespace check + fmt/check + strict clippy + all-feature tests"
	@echo "  bench        Run benchmarks (BENCH_ARGS=)"
	@echo "  bench-primitives Run the live CPU/GPU primitive scale matrix (A=)"
	@echo "  test-primitives-benchmark-smoke Run all primitive fixtures on CPU/GPU at smoke scale"
	@echo "  test-granular Granular CPU unit tests"
	@echo "  test-granular-gpu Granular GPU parity, free fall, rest and emitter checks (A=filter)"
	@echo "  test-granular-repose Poured-heap angle of repose against the friction angle (about 1 min)"
	@echo "  test-granular-collapse Column collapse runout against Lube et al. 2005 (about 15 s)"
	@echo "  test-granular-silo Slot silo discharge against the Beverloo 3/2 law (about 3 min)"
	@echo "  test-granular-bodies Rigid bodies on sand: resting load and impact depth (about 30 s)"
	@echo "  test-granular-wheel Forced-slip wheel against Wong-Reece pull, torque and sinkage"
	@echo "  test-granular-footprint Shoe-sole SDF stamp: imprint depth, arch and rim"
	@echo "  test-granular-cohesion  Damp sand: standing cut, critical height against Rankine, stamp walls (about 2 min)"
	@echo "  test-granular-rest      Settled dry column and damp block keep their height for 10 s"
	@echo "  test-granular-sparse    Sparse grid storage follows the grains, grows and reports overflow"
	@echo "  test-granular-field     Four-wheel cart ruts a 10 m x 4 m bed; step time and memory"
	@echo "  test-granular-agarwal   Wheel C on medium sand against Agarwal et al. 2019 in a 3D bin, one GPU_LOCK per run, and the grid error"
	@echo "  test-granular-coupling  Rigid-world bodies on sand: resting box, tipping foot, paddle drag, motor cart"
	@echo "  test-granular-mirror    Half domains against a mirror face match the whole domain: column collapse, stretched block"
	@echo "  bench-granular Granular substep timing (A='100000 300000 1000000')"
	@echo "  capture-sand-mound Render a steel ball driven through dry and damp mounds, in section (GRANULAR_VIDEO_DIR=)"
	@echo "  capture-sand-stamp Render a waffle stamp pressed into dry and damp beds (GRANULAR_VIDEO_DIR=)"
	@echo "  verify-granular-video Probe a video and extract five check frames (V=)"
	@echo "  bench-sensors Run GPU sensor benchmarks (SENSOR_BENCH=bench_scene_queries A=)"
	@echo "  bench-sensors-latency Record per-frame latency matrix with build/device metadata"
	@echo "  sensor-bench-info Print source fingerprint, toolchain and device metadata"
	@echo "  docs         Build documentation with mdbook (DOCS_DIR=)"
	@echo "  release      Create a new release (TYPE=patch|minor|major|m.m.p)"
	@echo "  clean        Remove Cargo build artifacts"
	@echo
	@echo "Examples:"
	@echo "  make run"
	@echo "  make run APP_PKG=other        # run a different package"
	@echo "  make run BACKEND=x11          # force X11 / XWayland (.envrc auto-detects)"
	@echo "  make run RUN_WITH=nixGL       # OpenGL wrapper instead of Vulkan"
	@echo "  make run RUN_WITH=            # no wrapper (native run)"
	@echo "  make test-gpu P=molla-geometry T=gjk_gpu A=--nocapture"
	@echo "  make test-ignored MODE=run BUDGET=840    # resumable slice of every ignored test"
	@echo "  make bench-sensors A=scene_queries_1024_rays/hierarchy.*warm"
	@echo "  make bench-sensors SENSOR_BENCH=bench_sensor_lidar A=--test"
	@echo

h: help

# --- B1 collision ---
COLLISION_GEOMETRY_TESTS := pair_matrix collider_kinds cpu_scene_queries runtime_shapes mesh_utils mesh_utils_hardened collision_mesh_cache prepared_bounds contact_materials contact_reduction mpr
COLLISION_SOLVER_TESTS := collision_contacts heightfield_and_sdf xpbd_trimesh xpbd_boxes cone_and_hull ellipsoid_collision runtime_capsule_manifold xpbd_forces xpbd_spin xpbd_load
COLLISION_GPU_TESTS := mpr_gpu sdf_bake_gpu hydroelastic_gpu
PRIMITIVE_CPU_LANES += test-collision-cpu
PRIMITIVE_GPU_LANES += test-collision-gpu
.PHONY: test-collision-cpu test-collision-gpu
test-collision-cpu:
	@$(MAKE) test APP_TARGET='-p molla-geometry --lib'
	@set -e; for t in $(COLLISION_GEOMETRY_TESTS); do $(MAKE) test APP_TARGET="-p molla-geometry --test $$t"; done
	@set -e; for t in $(COLLISION_SOLVER_TESTS); do $(MAKE) test APP_TARGET="-p molla-solvers --test $$t"; done
	@$(MAKE) test APP_TARGET='-p molla --test oracle_newton'

test-collision-gpu:
	@set -e; for t in $(COLLISION_GPU_TESTS); do $(MAKE) test-gpu P=molla-geometry T=$$t A='--nocapture --test-threads=1'; done

# --- Examples (examples/, one runner for every scene and app) ---
#   make examples-list [TOPIC=sand]
#   make example NAME=apple_tree [ARGS='--verify-tools']
#   make verify-example NAME=pendulum [SECONDS=4]
#   make verify-examples [TOPIC=vehicles]
#   make record-example NAME=pendulum [SECONDS=10] [EXAMPLES_OUT=target/examples]
EXAMPLES_BIN ?= $(or $(CARGO_TARGET_DIR),$(TOP_DIR)/target)/release/molla-examples
EXAMPLES_OUT ?= target/examples
EXAMPLE_SECONDS = $(if $(SECONDS),--seconds $(SECONDS),)
EXAMPLE_TOPIC = $(if $(TOPIC),--topic $(TOPIC),)
.PHONY: build-examples examples-list example verify-example verify-examples record-example record-examples test-examples

build-examples:
	@$(CARGO) build -q --release -p molla-examples

examples-list: build-examples
	@$(EXAMPLES_BIN) list $(EXAMPLE_TOPIC)

example: build-examples
	@test -n "$(NAME)" || { echo "usage: make example NAME=<name> [ARGS=...]"; exit 2; }
	@$(RUN_WITH) $(EXAMPLES_BIN) run $(NAME) $(ARGS)

verify-example: build-examples
	@test -n "$(NAME)" || { echo "usage: make verify-example NAME=<name> [SECONDS=s]"; exit 2; }
	@$(RUN_WITH) $(EXAMPLES_BIN) verify $(NAME) $(EXAMPLE_SECONDS)

verify-examples: build-examples
	@failed=; for name in $$($(EXAMPLES_BIN) list --names $(EXAMPLE_TOPIC)); do \
		$(RUN_WITH) $(EXAMPLES_BIN) verify $$name $(EXAMPLE_SECONDS) || failed="$$failed $$name"; \
	done; \
	test -z "$$failed" || { echo "examples failed:$$failed"; exit 1; }

record-example: build-examples
	@test -n "$(NAME)" || { echo "usage: make record-example NAME=<name> [SECONDS=s]"; exit 2; }
	@mkdir -p '$(EXAMPLES_OUT)'
	@rm -f '$(EXAMPLES_OUT)/$(NAME).mp4' '$(EXAMPLES_OUT)/$(NAME).txt'
	@$(RUN_WITH) $(EXAMPLES_BIN) record $(NAME) --video '$(EXAMPLES_OUT)/$(NAME).mp4' $(EXAMPLE_SECONDS)

record-examples: build-examples
	@mkdir -p '$(EXAMPLES_OUT)'
	@failed=; for name in $$($(EXAMPLES_BIN) list --names $(EXAMPLE_TOPIC)); do \
		rm -f "$(EXAMPLES_OUT)/$$name.mp4" "$(EXAMPLES_OUT)/$$name.txt"; \
		$(RUN_WITH) $(EXAMPLES_BIN) record $$name --video "$(EXAMPLES_OUT)/$$name.mp4" $(EXAMPLE_SECONDS) || failed="$$failed $$name"; \
	done; \
	test -z "$$failed" || { echo "examples failed:$$failed"; exit 1; }

# The GPU scene smoke test holds GPU_LOCK; point it at the lock other GPU jobs share.
GPU_LOCK ?= $(or $(CARGO_TARGET_DIR),$(TOP_DIR)/target)/gpu.lock
test-examples:
	@$(CARGO) test --release -p molla-examples $(A)
	@mkdir -p '$(dir $(GPU_LOCK))'
	@flock '$(GPU_LOCK)' $(RUN_WITH) $(CARGO) test --release -p molla-examples gpu_scenes_build -- --ignored

# --- C1 deformables ---
DEFORMABLE_CPU_TESTS := vbd_start vbd_cloth_fem vbd_cloth_cpu vbd_cables_cpu vbd_cable_stretch vbd_parallel vbd_stretch_cap vbd_tolerance vbd_energy_projection vbd_air vbd_tets_cpu vbd_viscosity soft_vt_contact soft_ee_contact soft_snap soft_friction soft_ccd soft_self_collision vbd_self_contact_rings soft_pair_ramp soft_rigid_contact soft_rigid_dynamic_oracle rubber_belt rubber_cords barrier_strain vbd_rigid_coupling xpbd_particle_shapes
DEFORMABLE_GPU_TESTS := vbd_cloth_gpu vbd_air_gpu vbd_stretch_cap_gpu vbd_cable_stretch_gpu vbd_substeps_gpu vbd_cloth_parity_gpu vbd_extended_gpu vbd_tets_gpu xpbd_particles_gpu soft_vt_contact_gpu soft_snap_gpu soft_friction_gpu soft_self_collision_gpu soft_pair_ramp_gpu tet_volume_gpu fem_material_force_gpu fem_material_linearization_gpu fem_material_patch_gpu fem_coupled_newton_gpu fem_gradient_precision_gpu fem_viscous_contact_iteration_gpu
.PHONY: test-deformables test-deformables-gpu
test-deformables:
	@$(CARGO) test --release -p molla-math --test constitutive --test constitutive_elements
	@$(CARGO) test --release -p molla-solvers --lib vbd
	@$(CARGO) test --release --no-fail-fast -p molla-solvers $(foreach t,$(DEFORMABLE_CPU_TESTS),--test $(t))

test-deformables-gpu:
	@$(RUN_WITH) $(CARGO) test --release --no-fail-fast -p molla-solvers --features $(GPU_FEATURES) $(foreach t,$(DEFORMABLE_GPU_TESTS),--test $(t)) -- --ignored --test-threads=1 $(A)

# --- D1 sensors ---
.PHONY: test-sensor-rig test-sensor-rig-gpu

test-sensor-rig:
	@$(CARGO) test -p molla-sensors --no-default-features --lib --test sensor_rig
	@$(CARGO) test -p molla-solvers --test spacecraft --test starship_physics

test-sensor-rig-gpu:
	@$(RUN_WITH) $(CARGO) test -p molla-sensors --features gpu --test sensor_rig_gpu --test sensor_contact_gpu --test sensor_aux_device_gpu -- --ignored --test-threads=1

# --- C2 coupled fluids ---
.PHONY: test-strands-rigid test-strands-rigid-gpu test-rigid-coupled
test-rigid-coupled:
	@$(MAKE) test APP_TARGET='--release -p molla-solvers --test rigid_coupled_step'

test-strands-rigid:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test strands_rigid'

test-strands-rigid-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=strands_rigid_gpu GPU_FEATURES=resource-counters RELEASE=1 A='--nocapture --test-threads=1'

.PHONY: test-air-drag test-sph test-sph-gpu test-sph-boundary-gpu test-sph-fsi-gpu test-sph-granular-gpu test-sph-dfsph-gpu test-sph-strong-gpu test-sph-coupled-gpu test-sph-pinch-gpu test-sph-grid-gpu test-fluids-gpu
SPH_GPU = $(MAKE) test-gpu P=molla-solvers GPU_FEATURES=resource-counters RELEASE=1 A='--nocapture --test-threads=1'

test-air-drag:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test air_drag'

test-sph:
	@$(MAKE) test APP_TARGET='--release -p molla-solvers --lib sph_'

test-sph-gpu:
	@$(SPH_GPU) T=sph_gpu

test-sph-boundary-gpu:
	@$(SPH_GPU) T=sph_boundary_gpu

test-sph-fsi-gpu:
	@$(SPH_GPU) T=sph_fsi_gpu

test-sph-granular-gpu:
	@$(SPH_GPU) T=sph_granular_gpu

test-sph-dfsph-gpu:
	@$(SPH_GPU) T=sph_dfsph_gpu

test-sph-strong-gpu:
	@$(SPH_GPU) T=sph_strong_coupling_gpu

test-sph-coupled-gpu:
	@$(SPH_GPU) T=sph_coupled_step_gpu

test-sph-pinch-gpu:
	@$(SPH_GPU) T=sph_pinch_gpu

test-sph-grid-gpu:
	@$(SPH_GPU) T=sph_grid_gpu

test-fluids-gpu: test-sph-gpu test-sph-boundary-gpu test-sph-fsi-gpu test-sph-granular-gpu test-sph-dfsph-gpu test-sph-strong-gpu test-sph-coupled-gpu test-sph-pinch-gpu test-sph-grid-gpu

# --- G1 autograd ---
AUTOGRAD_TESTS := semi_implicit_adjoint featherstone_adjoint trajopt_ilqr
PRIMITIVE_CPU_LANES += test-autograd
.PHONY: test-autograd

test-autograd:
	@$(MAKE) test APP_TARGET='-p molla-autograd --lib'
	@set -e; for t in $(AUTOGRAD_TESTS); do $(MAKE) test APP_TARGET="-p molla-autograd --test $$t"; done
	@$(MAKE) test APP_TARGET='-p molla-optim --lib'

# --- A3 model layer ---
PRIMITIVE_CPU_LANES += test-model-layer
PRIMITIVE_GPU_LANES += test-model-layer-gpu
.PHONY: test-model-layer test-model-layer-gpu

test-model-layer:
	@$(MAKE) test APP_TARGET='-p molla-sim --test model_layer'
	@$(MAKE) test APP_TARGET='-p molla-solvers --test model_layer_forces --test model_layer_demo_api --test actuator_constants --test analysis'

test-model-layer-gpu:
	@$(RUN_WITH) $(CARGO) test -p molla-actuators --features gpu --test actuator_bank_gpu --test actuator_neural_lstm_gpu -- --ignored --test-threads=1

# --- D2 cameras lidar ---
PRIMITIVE_CPU_LANES += test-cameras-lidar
PRIMITIVE_GPU_LANES += test-cameras-lidar-gpu
CAMERAS_LIDAR_GPU_TESTS := lidar_truth_gpu camera_truth_gpu scene_deformable_gpu scene_particle_cloud_gpu sensor_world_filter_gpu sensor_generic_world_gpu camera_lights_gpu sensor_visibility_gpu camera_textures_gpu camera_motion_gpu camera_boxes_gpu camera_noise_gpu camera_shutter_gpu
.PHONY: test-cameras-lidar test-cameras-lidar-gpu

test-cameras-lidar:
	@$(MAKE) test APP_TARGET='-p molla-sensors --lib lidar'
	@$(MAKE) test APP_TARGET='-p molla-sensors --lib camera_model'
	@$(MAKE) test APP_TARGET='-p molla-sensors --lib ray_query'
	@$(MAKE) test APP_TARGET='-p molla-sensors --lib ray_sensors'
	@$(MAKE) test APP_TARGET='-p molla-sensors --lib camera_light'
	@$(MAKE) test APP_TARGET='-p molla-sensors --lib texture'
	@$(MAKE) test APP_TARGET='-p molla-sensors --lib camera_noise'
	@$(MAKE) test APP_TARGET='-p molla-sensors --lib camera_shutter'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --test camera_shaders'

test-cameras-lidar-gpu:
	@set -e; for t in $(CAMERAS_LIDAR_GPU_TESTS); do $(MAKE) test-gpu P=molla-sensors T=$$t A='--test-threads=1'; done

# --- R1 radar sonar ---
ECHO_GPU_TESTS := echo_gpu sensor_generic_gpu
PRIMITIVE_CPU_LANES += test-radar-sonar
PRIMITIVE_GPU_LANES += test-radar-sonar-gpu
.PHONY: test-radar-sonar test-radar-sonar-gpu

test-radar-sonar:
	@$(MAKE) test APP_TARGET='--release -p molla-sensors --lib -- echo:: radar:: sonar::'
	@$(MAKE) test APP_TARGET='--release -p molla-sensors --test echo_radar --test echo_sonar'

test-radar-sonar-gpu:
	@set -e; for t in $(ECHO_GPU_TESTS); do $(MAKE) test-gpu P=molla-sensors T=$$t RELEASE=1 A='--test-threads=1'; done

# --- V1 vehicles ---
PRIMITIVE_CPU_LANES += test-vehicles
PRIMITIVE_GPU_LANES += test-vehicles-gpu
PRIMITIVE_CPU_LANES += test-terrain
.PHONY: test-terrain test-vehicles test-vehicles-gpu

test-terrain:
	@$(MAKE) test APP_TARGET='-p molla-terrain'

test-vehicles:
	@$(MAKE) test APP_TARGET='-p molla-vehicle --lib'
	@$(MAKE) test APP_TARGET='--release -p molla-terrain -- --include-ignored'
	@$(MAKE) test APP_TARGET='--release -p molla-combustion'
	@$(MAKE) test APP_TARGET='--release -p molla-fuelcell'
	@$(MAKE) test APP_TARGET='--release -p molla-vehicle --features combustion --lib combustion'
	@$(MAKE) test APP_TARGET='-p molla-solvers --release --test vehicle --test wheel_forces --test track_forces --test tracked --test soil --test soil_moves'

test-vehicles-gpu:
	@$(CARGO) test -p molla-solvers --features gpu --release --lib tire_gpu
	@$(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --release --test tire_gpu -- --ignored --test-threads=1
	@$(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --release --lib wheel_forces::device::tests -- --ignored --test-threads=1
	@$(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --release --test wheel_forces_gpu -- --ignored --test-threads=1
