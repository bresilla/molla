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
APP_PKG ?= molla_cables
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
CABLE_PROFILE ?= --release
APPLE_SKEL ?= ../../../../OUSD/appleskel
APPLE_TREE_INPUT ?= $(APPLE_SKEL)/examples/pipeline_output/apple_trees/tree1/Characterization/paper_dataset/tree1_characterization.json
TEST_ALL_ARGS ?=
PRIMITIVE_BENCH_PROFILE ?= release
SENSOR_BENCH ?= bench_scene_queries
SENSOR_BENCH_PKG ?= molla-sensors
LATENCY_BENCH ?= bench_sensor_latency
NVIDIA_SMI ?= nvidia-smi
FMT_ARGS ?=
VIDEO_OUTPUT ?= artifacts/apple-tree-clean/molla-alpha-0.0.1-1080p.mp4
SHOWCASE_REPORT ?= target/apple-showcase-check.json
VIDEO_BUNDLE ?= artifacts/molla-apple-tree-clean.zip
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

.PHONY: run-cables test-cables
bench-cable-branches:
	@$(RUN_WITH) $(CARGO) run $(REL) -p molla_cables -- --bench-branches

run-cables:
	@$(RUN_WITH) $(CARGO) run $(CABLE_PROFILE) -p molla_cables -- $(CABLE_ARGS)

.PHONY: import-apple-tree run-apple-tree test-apple-tree test-apple-tree-ui test-apple-tree-recovery test-apple-tree-tools bench-apple-tree
import-apple-tree:
	@mkdir -p bin/molla_cables/data
	@jq '{tree_id, geometry}' "$(APPLE_TREE_INPUT)" > bin/molla_cables/data/apple_tree1.json.tmp
	@mv bin/molla_cables/data/apple_tree1.json.tmp bin/molla_cables/data/apple_tree1.json

run-apple-tree:
	@$(RUN_WITH) $(CARGO) run $(CABLE_PROFILE) -p molla_cables --bin molla_apple_tree -- $(TREE_ARGS)

.PHONY: run-leafy-tree test-leafy-tree test-leafy-tree-ui test-leafy-tree-matrix test-attachments test-attachments-gpu
run-leafy-tree:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- $(TREE_ARGS)

test-leafy-tree:
	@$(MAKE) test APP_TARGET='--release -p molla_cables --bin molla_leafy_tree'
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --verify

test-leafy-tree-ui:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --verify-ui $(TREE_ARGS)

test-leafy-tree-matrix:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --verify-matrix

LEAFY_VIDEO_OUTPUT ?= artifacts/leafy-tree-video/molla-leafy-alpha-0.0.1-1080p.mp4
LEAFY_SHOWCASE_REPORT ?= artifacts/leafy-tree-video/verification.json
LEAFY_DETAIL_OUTPUT ?= artifacts/leafy-tree-detail/molla-leafy-bending-1080p.mp4
LEAFY_FRACTURE_PREVIEW ?= target/leafy-fracture-preview.mp4

.PHONY: capture-leafy-detail test-leafy-detail verify-leafy-detail bundle-leafy-detail preview-leafy-fracture
capture-leafy-detail:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --detail-video '$(LEAFY_DETAIL_OUTPUT)'

preview-leafy-fracture:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --fracture-preview '$(LEAFY_FRACTURE_PREVIEW)'

.PHONY: test-leafy-detail-bend
test-leafy-detail-bend:
	@$(RUN_WITH) $(CARGO) test --release -p molla_cables --bin molla_leafy_tree distal_bend_moves_visibly_without_fracture -- --ignored --nocapture

.PHONY: test-leafy-overlay
test-leafy-overlay:
	@$(RUN_WITH) $(CARGO) test --release -p molla_cables --bin molla_leafy_tree watermark_is_present_in_captured_frame -- --ignored --nocapture

test-leafy-detail:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --verify-detail target/leafy-detail-check.json
	@bash bin/molla_cables/verify_detail_manifest.sh target/leafy-detail-check.json

verify-leafy-detail:
	@bash bin/molla_cables/verify_video.sh '$(LEAFY_DETAIL_OUTPUT)'
	@bash bin/molla_cables/inspect_detail_video.sh '$(LEAFY_DETAIL_OUTPUT)'

bundle-leafy-detail: verify-leafy-detail
	@$(MAKE) bundle-apple-tree-video VIDEO_OUTPUT='$(LEAFY_DETAIL_OUTPUT)' VIDEO_BUNDLE=artifacts/molla-leafy-bending-1080p.zip
	@unzip -t artifacts/molla-leafy-bending-1080p.zip

.PHONY: capture-leafy-tree test-leafy-tree-showcase test-leafy-tree-capture verify-leafy-tree-video test-leafy-tree-intro
capture-leafy-tree:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --showcase-video '$(LEAFY_VIDEO_OUTPUT)'

test-leafy-tree-showcase:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --verify-showcase '$(LEAFY_SHOWCASE_REPORT)'

test-leafy-tree-intro:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --verify-intro target/leafy-intro.json

.PHONY: probe-leafy-tree-release
probe-leafy-tree-release:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --probe-release

test-leafy-tree-capture:
	@directory=$$(mktemp -d); \
	$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_leafy_tree -- --capture-smoke "$$directory/smoke.mp4" && \
	ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames -of json "$$directory/smoke.mp4" | \
	jq -e '.streams[0] | .width == 1920 and .height == 1080 and .nb_frames == "30"'; \
	result=$$?; echo "Leafy capture smoke artifacts: $$directory"; exit $$result

verify-leafy-tree-video:
	@jq -e '.leaves_total == 420 and .leaf_strength_multiplier_vs_original == 2.2 and .opening_leaves_shed >= 5 and .opening_leaves_shed <= 60 and .leaves_attached >= 0 and .leaves_attached <= .leaves_total and ([.events[] | select(.kind == "shake_finished")][-1].frame < [.events[] | select(.kind == "rough_break")][0].frame)' '$(basename $(LEAFY_VIDEO_OUTPUT)).json' > /dev/null
	@jq -e '([.events[] | select(.kind == "delayed_load_failure")] | length) == 1 and ([.events[] | select(.kind == "delayed_load_failure")][0].frame > [.events[] | select(.kind == "rough_break")][0].frame) and ([.events[] | select(.kind == "released_control")][0].data | .failures == 0 and .control_seconds >= 3)' '$(basename $(LEAFY_VIDEO_OUTPUT)).json' > /dev/null
	@bash bin/molla_cables/verify_video.sh '$(LEAFY_VIDEO_OUTPUT)'
	@ffmpeg -v error -y -ss 3.5 -t 10 -i '$(LEAFY_VIDEO_OUTPUT)' -vf 'fps=4,scale=480:-1,tile=8x5:padding=4:margin=4:color=0x0f151f' -frames:v 1 '$(dir $(LEAFY_VIDEO_OUTPUT))shake-sequence.png'

.PHONY: bundle-leafy-tree-video
bundle-leafy-tree-video: verify-leafy-tree-video
	@$(MAKE) bundle-apple-tree-video VIDEO_OUTPUT='$(LEAFY_VIDEO_OUTPUT)' VIDEO_BUNDLE='artifacts/molla-leafy-tree-1080p.zip'
	@unzip -t artifacts/molla-leafy-tree-1080p.zip

LEAFY_PREVIEW_SOURCE ?= $(LEAFY_VIDEO_OUTPUT)
.PHONY: preview-leafy-tree-video
preview-leafy-tree-video:
	@ffmpeg -v error -n -i '$(LEAFY_PREVIEW_SOURCE)' -frames:v 405 -an -c:v libx264 -preset medium -crf 17 -pix_fmt yuv420p -movflags +faststart artifacts/leafy-tree-opening-preview.mp4
	@ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames -of json artifacts/leafy-tree-opening-preview.mp4 | jq -e '.streams[0] | .width == 1920 and .height == 1080 and .nb_frames == "405"'

test-attachments:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test attachments'
	@$(MAKE) test APP_TARGET='-p molla-kernels --test attachments_shader'

test-attachments-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=attachments RELEASE=1 A='--nocapture --test-threads=1'

test-apple-tree:
	@$(MAKE) test APP_TARGET='--release -p molla_cables --bin molla_apple_tree'
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --verify $(TREE_ARGS)

test-apple-tree-ui:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --verify-ui $(TREE_ARGS)

test-apple-tree-recovery:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --verify-recovery $(TREE_ARGS)

test-apple-tree-tools:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --verify-tools $(TREE_ARGS)

.PHONY: test-apple-tree-grab-ui test-apple-tree-grab-ui-matrix test-apple-tree-grab test-apple-tree-grab-matrix
test-apple-tree-grab-matrix:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --verify-grab-matrix $(TREE_ARGS)

test-apple-tree-grab:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --verify-grab $(TREE_ARGS)

.PHONY: probe-apple-tree-showcase
probe-apple-tree-showcase:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --probe-showcase $(TREE_ARGS)

.PHONY: probe-apple-tree-release
probe-apple-tree-release:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --probe-release-gap

.PHONY: test-apple-tree-capture
test-apple-tree-capture:
	@directory=$$(mktemp -d); \
	$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --capture-smoke "$$directory/smoke.mp4" && \
	ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames -of json "$$directory/smoke.mp4" | \
	jq -e '.streams[0] | .width == 1920 and .height == 1080 and .nb_frames == "30"'; \
	result=$$?; echo "Capture smoke artifacts: $$directory"; exit $$result

.PHONY: capture-apple-tree test-apple-tree-showcase
capture-apple-tree:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --showcase-video '$(VIDEO_OUTPUT)'

test-apple-tree-showcase:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --verify-showcase '$(SHOWCASE_REPORT)'

.PHONY: verify-apple-tree-video
verify-apple-tree-video:
	@bash bin/molla_cables/verify_video.sh '$(VIDEO_OUTPUT)'

.PHONY: bundle-apple-tree-video
bundle-apple-tree-video: verify-apple-tree-video
	@test ! -e '$(VIDEO_BUNDLE)' || { echo 'Video bundle already exists'; exit 1; }
	@directory=$$(dirname '$(VIDEO_OUTPUT)'); \
	cp ACKNOWLEDGEMENT.md "$$directory/ACKNOWLEDGEMENT.md"; \
	cp bin/molla_cables/data/ATTRIBUTION.md "$$directory/TREE_DATA_ATTRIBUTION.md"; \
	(cd "$$directory" && sha256sum *.mp4 > SHA256SUMS); \
	zip -j '$(VIDEO_BUNDLE)' "$$directory"/*.mp4 "$$directory"/*.json "$$directory"/*.md "$$directory"/cover.png "$$directory"/contact-sheet.png "$$directory"/SHA256SUMS

test-apple-tree-grab-ui:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --verify-grab-ui $(TREE_ARGS)

test-apple-tree-grab-ui-matrix:
	@set -e; for mode in gentle load; do \
		for pair in '0 0' '8 90' '16 180' '24 270' '32 45' '40 135'; do \
			read -r pick angle <<< "$$pair"; \
			flag=--allow-intact; [ "$$mode" != gentle ] || flag=--gentle; \
			$(MAKE) test-apple-tree-grab-ui TREE_ARGS="$$flag --grab-pick $$pick --grab-angle $$angle --screenshot /tmp/molla-apple-grab-ui-$$mode-$$pick.png"; \
		done; \
	done
	@$(MAKE) test-apple-tree-grab-ui TREE_ARGS='--screenshot /tmp/molla-apple-grab-ui-fracture.png'

bench-apple-tree:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_apple_tree -- --bench $(TREE_ARGS)

test-cables:
	@$(RUN_WITH) $(CARGO) run $(REL) -p molla_cables -- --verify

.PHONY: test-cable-branches test-cable-ui test-cable-click-ui test-cable-break-ui
test-cable-branches:
	@$(MAKE) test APP_TARGET='-p molla_cables'
	@$(RUN_WITH) $(CARGO) run $(REL) -p molla_cables -- --verify-branches

test-cable-ui:
	@$(RUN_WITH) $(CARGO) run $(REL) -p molla_cables -- --verify-ui $(CABLE_ARGS)

test-cable-click-ui:
	@$(RUN_WITH) $(CARGO) run $(REL) -p molla_cables -- --verify-click-ui $(CABLE_ARGS)

test-cable-break-ui:
	@$(RUN_WITH) $(CARGO) run $(REL) -p molla_cables -- --verify-click-ui --scene 4 $(CABLE_ARGS)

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

.PHONY: run-drone-orchard test-drone-orchard verify-drone-orchard verify-drone-orchard-row probe-drone-orchard capture-drone-orchard
ORCHARD_ARGS ?=
ORCHARD_SECONDS ?= 78
ORCHARD_REPORT ?= artifacts/drone-orchard/probe.json
ORCHARD_VIDEO ?= artifacts/drone-orchard/showcase.mp4
AG_BASELINE_REPORT ?= artifacts/ag-spray/ag-orchard-full-1080p.json
AG_RETENTION_REDUCTION ?= 0.20
AG_RETENTION_TOLERANCE ?= 0.03
AG_SETTLING_BASELINE_REPORT ?= artifacts/ag-spray/final/ag-orchard-full-1080p.json
ORCHARD_PREVIEW_START ?= 0
ORCHARD_BASELINE_REPORT ?= artifacts/drone-orchard/border-baseline.json
ORCHARD_BASELINE_STATE ?= artifacts/drone-orchard/border-baseline-state.json
ORCHARD_STATE ?= artifacts/drone-orchard/free-leaves-sway-state.json
.PHONY: import-drone-asset
.PHONY: import-mavic-asset
import-mavic-asset:
	@mkdir -p bin/molla_cables/data/drone
	@curl --fail --location --max-time 60 'https://raw.githubusercontent.com/Lexik-mqslll/Skyfront/31f4791441329e969968d3793fd3f41b5e8c516b/src/main/resources/assets/sfw/models/entity/drone.glb' -o bin/molla_cables/data/drone/mavic-3.glb.tmp
	@echo '48afb1bb7fe461e1e6ef1df824a768098a1b170f920fb98ed38ed24eeb33a7a5  bin/molla_cables/data/drone/mavic-3.glb.tmp' | sha256sum --check
	@mv bin/molla_cables/data/drone/mavic-3.glb.tmp bin/molla_cables/data/drone/mavic-3.glb
FOLIAGE_SOURCE ?= target/foliage-src
FOLIAGE_ASSETS := \
	Leaf001:5e1dcb8bfa04734cc3964c5f673b002cd03110ecb20a110db9cc20095f87d8bb \
	LeafSet001:26b43318e64ae442241f396309e78ee772dac53577bd92edc450d294b46ae9ba \
	LeafSet003:3b6b8a128c4809f9a924fb13f769a014c8258c25a19c77b2f658369363afc000 \
	LeafSet014:8065d616032cc3a2dfa7ff40ba716e483b7fc854ae8c8f03fa95ada2cb7fccc6 \
	LeafSet022:2af6b5d525c16b32dd8574ae07f37a78a42b198327500777a6512e041644f9c7 \
	LeafSet024:5e750c97b02717b94284128704039563acdd40e3b01a2b4a852c08eff61f5621 \
	Bark003:8a46c556a103194f314bd3e6414746fba7b65a7964cb99e47f8cc65360a9318d \
	Bark004:1ef152366455b01423e1e8498db430fea691bda8cb388f235cbec49bd94eb7ea \
	Bark005:8d48cc49ed3f1a655455ae2e746a8a1cfdd6447562d8127fd89f82acff527a96
.PHONY: import-foliage-textures
import-foliage-textures:
	@mkdir -p $(FOLIAGE_SOURCE)
	@set -e; for entry in $(FOLIAGE_ASSETS); do \
		id=$${entry%%:*}; sum=$${entry##*:}; zip=$(FOLIAGE_SOURCE)/$${id}_2K-JPG.zip; \
		[ -f $$zip ] || curl --fail --location --max-time 300 "https://ambientcg.com/get?file=$${id}_2K-JPG.zip" -o $$zip; \
		echo "$$sum  $$zip" | sha256sum --check --quiet; \
		rm -rf $(FOLIAGE_SOURCE)/$${id}_2K-JPG; unzip -q $$zip -d $(FOLIAGE_SOURCE)/$${id}_2K-JPG; \
	done
	@$(CARGO) run --release -p molla_cables --bin molla_foliage_bake -- $(FOLIAGE_SOURCE) bin/molla_cables/data/foliage
import-drone-asset:
	@mkdir -p bin/molla_cables/data/drone
	@curl --fail --location --max-time 60 'https://files.innerscene.com/library/quadcopter-with-flight-electronics-a25968c1/7bbe389047145edeb575/quadcopter-original.glb' -o bin/molla_cables/data/drone/quadcopter-original.glb.tmp
	@echo '24d1ac5804afea4076df2b4bc65ce780764d01619eb5fc08900480471cc43a0d  bin/molla_cables/data/drone/quadcopter-original.glb.tmp' | sha256sum --check
	@mv bin/molla_cables/data/drone/quadcopter-original.glb.tmp bin/molla_cables/data/drone/quadcopter-original.glb
run-drone-orchard:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_drone_orchard -- $(ORCHARD_ARGS)
test-drone-orchard:
	@$(MAKE) test APP_TARGET='--release -p molla_cables --bin molla_drone_orchard'
.PHONY: run-space-docking verify-space-docking capture-space-docking
SPACE_ARGS ?=
SPACE_REPORT ?= artifacts/space-docking/verify.json
SPACE_VIDEO ?= artifacts/space-docking/showcase.mp4
run-space-docking:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_space_docking -- $(SPACE_ARGS)
verify-space-docking:
	@$(CARGO) run --release -p molla_cables --bin molla_space_docking -- --verify $(SPACE_REPORT) $(SPACE_ARGS)
capture-space-docking:
	@$(RUN_WITH) $(CARGO) run --release -p molla_cables --bin molla_space_docking -- --video $(SPACE_VIDEO) $(SPACE_ARGS)
.PHONY: run-ag-orchard capture-ag-orchard test-ag-spray verify-ag-spray verify-ag-retention verify-ag-settling
run-ag-orchard:
	@$(MAKE) run-drone-orchard ORCHARD_ARGS='--ag-spray $(ORCHARD_ARGS)'
capture-ag-orchard:
	@$(MAKE) capture-drone-orchard ORCHARD_ARGS='--ag-spray $(ORCHARD_ARGS)'
AG_CROSSWIND ?= 3.5
.PHONY: capture-ag-crosswind
capture-ag-crosswind:
	@$(MAKE) capture-ag-orchard ORCHARD_SECONDS=140 ORCHARD_ARGS='--crosswind $(AG_CROSSWIND) $(ORCHARD_ARGS)'
.PHONY: verify-ag-crosswind
verify-ag-crosswind:
	@$(MAKE) verify-ag-spray ORCHARD_SECONDS=140
	@jq -e -f bin/molla_cables/verify_ag_crosswind.jq '$(basename $(ORCHARD_VIDEO)).json'
test-ag-spray:
	@$(MAKE) test APP_TARGET='--release -p molla-solvers --lib airflow::droplet'
	@$(MAKE) test-drone-orchard
verify-ag-spray:
	@jq -e -f bin/molla_cables/verify_ag_spray.jq '$(basename $(ORCHARD_VIDEO)).json'
	@$(MAKE) verify-orchard-video
verify-ag-retention:
	@jq -n -e --argjson target '$(AG_RETENTION_REDUCTION)' --argjson tolerance '$(AG_RETENTION_TOLERANCE)' --slurpfile baseline '$(AG_BASELINE_REPORT)' --slurpfile current '$(basename $(ORCHARD_VIDEO)).json' -f bin/molla_cables/verify_ag_retention.jq
verify-ag-settling:
	@jq -n -e --slurpfile baseline '$(AG_SETTLING_BASELINE_REPORT)' --slurpfile current '$(basename $(ORCHARD_VIDEO)).json' -f bin/molla_cables/verify_ag_settling.jq
.PHONY: test-studio-upload
test-studio-upload:
	@$(RUN_WITH) $(CARGO) test --release -p molla_cables --bin molla_drone_orchard studio::tests::bounded_renderer_upload -- --ignored --nocapture --test-threads=1
verify-drone-orchard:
	@$(MAKE) run-drone-orchard ORCHARD_ARGS='--verify $(ORCHARD_REPORT) --seconds 4 $(ORCHARD_ARGS)'
verify-drone-orchard-row:
	@$(MAKE) run-drone-orchard ORCHARD_ARGS='--verify-row $(ORCHARD_REPORT) --seconds 78 $(ORCHARD_ARGS)'
probe-drone-orchard:
	@$(MAKE) run-drone-orchard ORCHARD_ARGS='--probe $(ORCHARD_REPORT) --seconds $(ORCHARD_SECONDS) $(ORCHARD_ARGS)'
capture-drone-orchard:
	@$(MAKE) run-drone-orchard ORCHARD_ARGS='--video $(ORCHARD_VIDEO) --seconds $(ORCHARD_SECONDS) $(ORCHARD_ARGS)'

.PHONY: capture-leaf-flight
capture-leaf-flight:
	@$(MAKE) capture-drone-orchard ORCHARD_ARGS='--leaf-lab $(ORCHARD_ARGS)'

.PHONY: capture-ag-model
capture-ag-model:
	@$(MAKE) capture-drone-orchard ORCHARD_SECONDS=12 ORCHARD_ARGS='--ag-model-lab $(ORCHARD_ARGS)'

.PHONY: capture-drone-flight verify-drone-flight
capture-drone-flight:
	@$(MAKE) capture-drone-orchard ORCHARD_SECONDS=30 ORCHARD_ARGS='--flight-lab $(ORCHARD_ARGS)'
verify-drone-flight:
	@jq -e -f bin/molla_cables/verify_drone_flight.jq '$(basename $(ORCHARD_VIDEO)).json'
	@$(MAKE) verify-orchard-video ORCHARD_SECONDS=30 ORCHARD_PREVIEW_START=3

.PHONY: verify-orchard-video
verify-orchard-video:
	@ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of json '$(ORCHARD_VIDEO)' | jq -e --argjson seconds '$(ORCHARD_SECONDS)' '.streams[0] | .width == 1920 and .height == 1080 and .r_frame_rate == "30/1" and (.nb_frames|tonumber) == ($$seconds * 30 | ceil)'
	@ffmpeg -v error -i '$(ORCHARD_VIDEO)' -f null -
	@ffmpeg -v error -y -ss '$(ORCHARD_PREVIEW_START)' -i '$(ORCHARD_VIDEO)' -vf 'fps=2,scale=480:-1,tile=4x2' -frames:v 1 '$(basename $(ORCHARD_VIDEO)).contact.png'

.PHONY: verify-orchard-leaf-transport
verify-orchard-leaf-transport:
	@jq -n -e --slurpfile before '$(ORCHARD_BASELINE_REPORT)' --slurpfile after '$(ORCHARD_REPORT)' --slurpfile first '$(ORCHARD_BASELINE_STATE)' --slurpfile last '$(ORCHARD_STATE)' -f bin/molla_cables/verify_leaf_transport.jq

.PHONY: verify-orchard-leaf-motion
verify-orchard-leaf-motion:
	@jq -n -e --slurpfile report '$(ORCHARD_REPORT)' --slurpfile state '$(ORCHARD_STATE)' -f bin/molla_cables/verify_leaf_motion.jq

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
	@$(MAKE) test APP_TARGET='-p molla-solvers --test barrier_contact --test barrier_fail_examples --test barrier_self_contact --test barrier_engine --test barrier_tet_strain --test barrier_abd --test barrier_friction --test barrier_geometry_cpu --test barrier_publication_cpu --test barrier_materials'

test-ppf-inputs:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features resource-counters --lib barrier_newton::validation::tests'

test-ppf-gpu:
	@$(MAKE) test-gpu P=molla-solvers T=barrier_newton_gpu A='--nocapture --test-threads=1'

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

.PHONY: test-primitives-program-cache-cpu test-primitives-program-cache-gpu
test-primitives-program-cache-cpu:
	@$(MAKE) test APP_TARGET='-p molla-compute --features gpu --lib'
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --lib featherstone::scratch_tests -- --nocapture'

test-primitives-program-cache-gpu:
	@$(RUN_WITH) $(CARGO) test -p molla-compute --features gpu --lib engine::tests::gpu_program_cache -- --ignored --nocapture --test-threads=1

test-primitives-contact-geometry-cpu:
	@$(MAKE) test APP_TARGET='-p molla-geometry --lib -- --nocapture'

test-primitives-impact-identity:
	@$(MAKE) test APP_TARGET='-p molla-solvers --features gpu --lib impact_episodes_gpu::tests -- --nocapture'

# GPU tests need a real wgpu adapter (see RUN_WITH) and are
# #[ignore]-marked. Pick the package P and test file T; pass extra args
# via A and add RELEASE=1 for perf lanes:
#   make test-gpu                                  # CPU/GPU parity lane
#   make test-gpu P=molla-geometry T=gjk_gpu A=--nocapture
#   make test-gpu P=molla-fem T=fem_ns_gpu RELEASE=1 A='--skip gpu_ns_perf...'
test-gpu:
	@$(RUN_WITH) $(CARGO) test $(REL) -p $(P) --features $(GPU_FEATURES) --test $(T) -- --ignored $(A)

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

.PHONY: test-soil-rigorous-native-geometry-acceleration
test-soil-rigorous-native-geometry-acceleration:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib paired_rigorous_native_geometry_tractor_acceleration_cost --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib paired_rigorous_native_geometry_tractor_acceleration_cost -- --ignored --nocapture --test-threads=1'

.PHONY: test-soil-switched-native-geometry-acceleration
test-soil-switched-native-geometry-acceleration:
	@$(MAKE) test APP_TARGET='-p molla-kernels --features gpu --release --lib paired_switched_native_geometry_tractor_acceleration_cost --no-run'
	@$(MAKE) test CARGO='timeout --kill-after=5s 90s $(RUN_WITH) cargo' APP_TARGET='-p molla-kernels --features gpu --release --lib paired_switched_native_geometry_tractor_acceleration_cost -- --ignored --nocapture --test-threads=1'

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
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test standalone_redundant_limits cpu_runtime_ -- --nocapture --test-threads=1

test-primitives-redundant-runtime-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_redundant_limits gpu_runtime_ -- --ignored --nocapture --test-threads=1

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
test-primitives-frame-reference-cpu:
	@$(CARGO) test -p molla-sim --features gpu --lib joint_frame_reference -- --nocapture

test-primitives-radial-cap-stages-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --lib radial_point_zero_cap_first_step_stages -- --ignored --nocapture --test-threads=1

test-primitives-redundant-limits-cpu:
	@timeout --kill-after=10s 120s $(CARGO) test -p molla-solvers --test standalone_redundant_limits -- --nocapture

test-primitives-redundant-limits-gpu:
	@timeout --kill-after=10s 120s $(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --test standalone_redundant_limits -- --ignored --nocapture --test-threads=1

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
#   make capture-sand-pour GRANULAR_VIDEO_DIR=target/videos
#   make verify-granular-video V=target/granular/sand_pour.mp4
GRANULAR_ICD ?= /run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json
GRANULAR_RUN ?= $(if $(wildcard $(GRANULAR_ICD)),env VK_ICD_FILENAMES=$(GRANULAR_ICD) LD_LIBRARY_PATH=$$LD_LIBRARY_PATH:/run/opengl-driver/lib,$(RUN_WITH))
GRANULAR_VIDEO_DIR ?= target/granular
.PHONY: test-granular test-granular-gpu test-granular-repose test-granular-collapse test-granular-silo test-granular-bodies test-granular-wheel test-granular-footprint test-granular-cohesion test-granular-rest test-granular-sparse test-granular-field test-granular-coupling bench-granular capture-sand-pour capture-sand-collapse capture-sand-silo capture-sand-impact capture-sand-wheel capture-sand-footprint capture-sand-castle capture-sand-mound capture-sand-stamp capture-sand-field verify-granular-video
test-granular:
	@$(CARGO) test -p molla-granular $(A)

test-granular-gpu:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test gpu -- --ignored --nocapture --test-threads=1 $(A)

test-granular-repose:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test repose -- --ignored --nocapture --test-threads=1 $(A)

test-granular-collapse:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test collapse -- --ignored --nocapture --test-threads=1 $(A)

test-granular-silo:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-granular --test silo -- --ignored --nocapture --test-threads=1 $(A)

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

test-granular-coupling:
	@$(GRANULAR_RUN) $(CARGO) test --release -p molla-solvers --features gpu --test granular_coupling -- --ignored --nocapture --test-threads=1 $(A)

bench-granular:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_bench -- $(A)

capture-sand-pour:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_pour -- $(GRANULAR_VIDEO_DIR)/sand_pour.mp4 $(A)

capture-sand-collapse:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_collapse -- $(GRANULAR_VIDEO_DIR)/sand_collapse.mp4

capture-sand-silo:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_silo -- $(GRANULAR_VIDEO_DIR)/sand_silo.mp4

capture-sand-impact:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_impact -- $(GRANULAR_VIDEO_DIR)/sand_impact.mp4

capture-sand-wheel:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_wheel -- $(GRANULAR_VIDEO_DIR)/sand_wheel.mp4

capture-sand-footprint:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_footprint -- $(GRANULAR_VIDEO_DIR)/sand_footprint.mp4

capture-sand-castle:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_castle -- $(GRANULAR_VIDEO_DIR)/sand_castle.mp4

capture-sand-mound:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_mound -- $(GRANULAR_VIDEO_DIR)/sand_mound.mp4

capture-sand-stamp:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_stamp -- $(GRANULAR_VIDEO_DIR)/sand_stamp.mp4

capture-sand-field:
	@$(GRANULAR_RUN) $(CARGO) run --release -p molla-granular --example sand_field -- $(GRANULAR_VIDEO_DIR)/sand_field.mp4 $(A)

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
	@echo "  test-granular-silo Slot silo discharge against the Beverloo 3/2 law (about 40 s)"
	@echo "  test-granular-bodies Rigid bodies on sand: resting load and impact depth (about 30 s)"
	@echo "  test-granular-wheel Forced-slip wheel against Wong-Reece pull, torque and sinkage"
	@echo "  test-granular-footprint Shoe-sole SDF stamp: imprint depth, arch and rim"
	@echo "  test-granular-cohesion  Damp sand: standing cut, critical height against Rankine, stamp walls (about 2 min)"
	@echo "  test-granular-rest      Settled dry column and damp block keep their height for 10 s"
	@echo "  test-granular-sparse    Sparse grid storage follows the grains, grows and reports overflow"
	@echo "  test-granular-field     Four-wheel cart ruts a 10 m x 4 m bed; step time and memory"
	@echo "  test-granular-coupling  Rigid-world bodies on sand: resting box, tipping foot, paddle drag, motor cart"
	@echo "  bench-granular Granular substep timing (A='100000 300000 1000000')"
	@echo "  capture-sand-pour Render the sand pour video (GRANULAR_VIDEO_DIR=, A=seconds)"
	@echo "  capture-sand-collapse Render the layered column collapse video (GRANULAR_VIDEO_DIR=)"
	@echo "  capture-sand-silo Render the layered silo discharge video (GRANULAR_VIDEO_DIR=)"
	@echo "  capture-sand-impact Render steel balls dropped into a sand bed, in section (GRANULAR_VIDEO_DIR=)"
	@echo "  capture-sand-wheel  Render a wheel driven at fixed slip through sand, in section (GRANULAR_VIDEO_DIR=)"
	@echo "  capture-sand-footprint Render a shoe-sole SDF stamp pressed into sand, in section (GRANULAR_VIDEO_DIR=)"
	@echo "  capture-sand-castle Render dry and damp sand castles side by side (GRANULAR_VIDEO_DIR=)"
	@echo "  capture-sand-mound Render a steel ball driven through dry and damp mounds, in section (GRANULAR_VIDEO_DIR=)"
	@echo "  capture-sand-stamp Render a waffle stamp pressed into dry and damp beds (GRANULAR_VIDEO_DIR=)"
	@echo "  capture-sand-field Render a cart rutting a 24 m x 3.5 m bed on the sparse grid (A=length width cell load)"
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
	@echo "  make bench-sensors A=scene_queries_1024_rays/hierarchy.*warm"
	@echo "  make bench-sensors SENSOR_BENCH=bench_sensor_lidar A=--test"
	@echo

h: help

# --- B1 collision ---
COLLISION_GEOMETRY_TESTS := pair_matrix collider_kinds cpu_scene_queries runtime_shapes mesh_utils mesh_utils_hardened collision_mesh_cache prepared_bounds contact_materials contact_reduction mpr
COLLISION_SOLVER_TESTS := collision_contacts heightfield_and_sdf xpbd_trimesh xpbd_boxes cone_and_hull ellipsoid_collision runtime_capsule_manifold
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

# --- E1 gallery ---
GALLERY_OUT ?= target/gallery
GALLERY_RUN = $(CARGO) run -q --release -p molla_cables --bin molla_gallery --

.PHONY: capture-gallery capture-gallery-all verify-gallery

capture-gallery:
	@test -n "$(SCENE)" || { echo "usage: make capture-gallery SCENE=<name>"; exit 2; }
	@mkdir -p '$(GALLERY_OUT)'
	@rm -f '$(GALLERY_OUT)/$(SCENE).mp4' '$(GALLERY_OUT)/$(SCENE).txt'
	@$(RUN_WITH) $(GALLERY_RUN) --scene $(SCENE) --video '$(GALLERY_OUT)/$(SCENE).mp4'

capture-gallery-all:
	@mkdir -p '$(GALLERY_OUT)'
	@for scene in $$($(GALLERY_RUN) --list | cut -f1); do \
		rm -f "$(GALLERY_OUT)/$$scene.mp4" "$(GALLERY_OUT)/$$scene.txt"; \
		$(RUN_WITH) $(GALLERY_RUN) --scene $$scene --video "$(GALLERY_OUT)/$$scene.mp4" || exit 1; \
	done

verify-gallery:
	@$(GALLERY_RUN) --verify $(if $(SCENE),--scene $(SCENE),)

# --- C1 deformables ---
DEFORMABLE_CPU_TESTS := vbd_cloth_fem vbd_cloth_cpu vbd_cables_cpu vbd_tets_cpu vbd_viscosity soft_vt_contact soft_ee_contact soft_friction soft_ccd soft_self_collision soft_rigid_contact soft_rigid_dynamic_oracle rubber_belt rubber_cords barrier_strain vbd_rigid_coupling xpbd_particle_shapes
DEFORMABLE_GPU_TESTS := vbd_cloth_gpu vbd_cloth_parity_gpu vbd_extended_gpu vbd_tets_gpu xpbd_particles_gpu soft_vt_contact_gpu soft_friction_gpu tet_volume_gpu fem_material_force_gpu fem_material_linearization_gpu fem_material_patch_gpu fem_coupled_newton_gpu fem_gradient_precision_gpu fem_viscous_contact_iteration_gpu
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
.PHONY: test-strands-rigid
test-strands-rigid:
	@$(MAKE) test APP_TARGET='-p molla-solvers --test strands_rigid'

.PHONY: test-air-drag test-sph test-sph-gpu test-sph-boundary-gpu test-sph-fsi-gpu test-sph-granular-gpu test-sph-dfsph-gpu test-sph-strong-gpu test-fluids-gpu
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

test-fluids-gpu: test-sph-gpu test-sph-boundary-gpu test-sph-fsi-gpu test-sph-granular-gpu test-sph-dfsph-gpu test-sph-strong-gpu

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
VEHICLE_SCENES := car_slalom car_abs tractor_pull diff_split_mu tracked_skid_steer vehicle_terrain
PRIMITIVE_CPU_LANES += test-vehicles
PRIMITIVE_GPU_LANES += test-vehicles-gpu
.PHONY: test-vehicles test-vehicles-gpu verify-vehicle-gallery

test-vehicles:
	@$(MAKE) test APP_TARGET='-p molla-vehicle --lib'
	@$(MAKE) test APP_TARGET='-p molla-solvers --release --test vehicle --test wheel_forces --test track_forces --test tracked --test soil'

test-vehicles-gpu:
	@$(CARGO) test -p molla-solvers --features gpu --release --lib tire_gpu
	@$(RUN_WITH) $(CARGO) test -p molla-solvers --features gpu --release --test tire_gpu -- --ignored --test-threads=1

verify-vehicle-gallery:
	@set -e; for scene in $(VEHICLE_SCENES); do $(MAKE) verify-gallery SCENE=$$scene; done
