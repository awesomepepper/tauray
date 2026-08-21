#ifndef TAURAY_SCENE_STAGE_HH
#define TAURAY_SCENE_STAGE_HH
#include "scene.hh"
#include "mesh.hh"
#include "stage.hh"
#include "light.hh"
#include "model.hh"
#include "compute_pipeline.hh"
#include "radix_sort.hh"
#include "sampler_table.hh"
#include "sampler.hh"
#include "timer.hh"
#include "atlas.hh"
#include "camera.hh"
#include "descriptor_set.hh"
#include <array>

namespace tr
{

enum class blas_strategy
{
    PER_MATERIAL,
    PER_MODEL,
    STATIC_MERGED_DYNAMIC_PER_MODEL,
    ALL_MERGED_STATIC
};

class scene_stage: public multi_device_stage
{
public:
    struct options
    {
        uint32_t max_instances = 1024;
        uint32_t max_lights = 128;
        uint32_t max_samplers = 128;
        uint32_t max_3d_samplers = 128;
        bool gather_emissive_triangles = false;
        bool pre_transform_vertices = false;
        bool shadow_mapping = false;
        bool alloc_sh_grids = false;
        blas_strategy group_strategy = blas_strategy::STATIC_MERGED_DYNAMIC_PER_MODEL;
        bool track_prev_tlas = false;
    };

    scene_stage(device_mask dev, const options& opt);

    void set_scene(scene* target);
    scene* get_scene() const;

    // Update categories, these are used for checking if individual aspects of
    // the scene have changed. This is needed so that stages can update their
    // command buffers on-demand.
    static inline constexpr uint32_t ENVMAP = 1<<0;
    static inline constexpr uint32_t GEOMETRY = 1<<1;
    static inline constexpr uint32_t LIGHT = 1<<2;
    static inline constexpr uint32_t MATERIAL = 1<<3;
    static inline constexpr uint32_t CAMERA = 1<<4;

    struct change_counters
    {
        uint32_t envmap;
        uint32_t geometry;
        uint32_t light;
        uint32_t material;
        // Changes only when the enabled camera identity/order or projection
        // changes. Camera transforms deliberately do not affect this counter.
        uint32_t camera;
    };

    bool check_update(uint32_t categories, uint32_t& prev_counter) const;
    change_counters get_change_counters() const;
    bool has_prev_tlas() const;
    // Revision of lighting state for which ReSTIR has no previous-frame GPU
    // representation (environment and directional lights). Temporal reuse
    // must be skipped when this changes.
    uint64_t get_temporal_light_revision() const;
    // Changes whenever a non-camera scene input that contributes to rendered
    // radiance changes. Accumulating renderers use this to avoid blending
    // samples from different scene states.
    uint64_t get_accumulation_revision() const;

    environment_map* get_environment_map() const;
    vec3 get_ambient() const;

    struct instance
    {
        mat4 transform;
        mat4 prev_transform;
        mat4 normal_transform;
        const material* mat;
        const mesh* m;
        // mesh::refresh_buffers() changes this ID even when the mesh object
        // address is stable. It is therefore part of topology identity.
        uint64_t mesh_id;
        const model* mod;
        uint64_t last_refresh_frame;
        bool flip_winding_order;
    };
    const std::vector<instance>& get_instances() const;

    const std::unordered_map<sh_grid*, texture>& get_sh_grid_textures() const;

    descriptor_set& get_descriptors();
    descriptor_set& get_raster_descriptors();
    descriptor_set& get_temporal_tables();
    const gpu_buffer& get_camera_data_buffer() const;
    size_t get_camera_count() const;

    void get_defines(std::map<std::string, std::string>& defines);

    struct shadow_map_instance
    {
        unsigned atlas_index;
        unsigned map_index;
        uvec2 face_size;
        float min_bias;
        float max_bias;
        vec2 radius;
        struct cam_transform
        {
            camera cam;
            mat4 transform;
        };
        std::vector<cam_transform> faces;
        struct cascade
        {
            unsigned atlas_index;
            vec2 offset;
            float scale;
            float bias_scale;
            cam_transform cam;
        };
        std::vector<cascade> cascades;
    };
    vec2 get_shadow_map_atlas_pixel_margin() const;
    const std::vector<shadow_map_instance>& get_shadow_maps() const;
    atlas* get_shadow_map_atlas() const;

protected:
    void update(uint32_t frame_index) override;

private:
    void record_command_buffers(size_t light_aabb_count, bool rebuild_as);
    void record_skinning(device_id id, uint32_t frame_index, vk::CommandBuffer cb);
    void record_as_build(device_id id, uint32_t frame_index, vk::CommandBuffer cb, size_t light_aabb_count, bool rebuild);
    void record_tri_light_extraction(device_id id, vk::CommandBuffer cb);
    void record_pre_transform(device_id id, vk::CommandBuffer cb);

    void init_descriptor_set_layout();
    void update_descriptor_set();

    bool prev_was_rebuild;
    size_t as_instance_count;

    uint32_t envmap_change_counter;
    uint32_t geometry_change_counter;
    uint32_t light_change_counter;
    uint32_t material_change_counter;
    uint32_t camera_change_counter;
    // Tracks descriptor/resource-handle replacement for pre-recorded stages.
    // It is intentionally separate from the semantic counters above.
    uint32_t descriptor_change_counter;
    uint64_t temporal_light_revision;
    uint64_t accumulation_revision;
    // Exact state consumed by envmap_stage push constants.  The environment
    // component can be mutated in place without an add/remove scene event.
    std::vector<uint32_t> environment_state;
    std::vector<uint32_t> next_environment_state;
    std::vector<uint32_t> temporal_light_state;
    std::vector<uint32_t> next_temporal_light_state;
    // Materials are public mutable structs and do not emit scene events. Keep
    // their three independent invalidation domains separate: numeric payload,
    // sampled-image identity and BLAS geometry flags.
    std::vector<uint32_t> material_payload_state;
    std::vector<uint32_t> next_material_payload_state;
    std::vector<uint32_t> material_texture_state;
    std::vector<uint32_t> next_material_texture_state;
    std::vector<uint32_t> material_as_state;
    std::vector<uint32_t> next_material_as_state;
    // Whether each instance participates in the recorded emissive-triangle
    // extraction dispatch list. This changes commands, but not mesh BLASes.
    std::vector<uint32_t> emissive_instance_state;
    std::vector<uint32_t> next_emissive_instance_state;
    // Exact state of inputs that can change without component events or
    // descriptor reallocations. The next-state vectors retain their capacity
    // across frames instead of allocating a temporary snapshot every update.
    std::vector<uint32_t> joint_state;
    std::vector<uint32_t> next_joint_state;
    std::vector<mat4> joint_transform_scratch;
    std::vector<uint32_t> sh_grid_state;
    std::vector<uint32_t> next_sh_grid_state;
    bool geometry_outdated;
    // Set by model add/remove events so a same-frame equal-count replacement
    // cannot evade the semantic geometry counter through pointer reuse.
    bool geometry_semantic_outdated;
    bool lights_outdated;
    bool descriptor_sets_initialized;

    // Canonical byte snapshots of the values copied into scene GPU buffers.
    // These deliberately omit animation-only geometry transforms so temporal
    // renderers can distinguish topology changes from ordinary motion.
    std::vector<uint8_t> environment_content_snapshot;
    std::vector<uint8_t> light_content_snapshot;
    std::vector<uint8_t> material_content_snapshot;
    std::vector<uint8_t> camera_layout_snapshot;

    unsigned force_instance_refresh_frames;
    scene* cur_scene;

    //==========================================================================
    // Light stuff
    //==========================================================================
    environment_map* envmap;
    vec3 ambient;
    // Previous-TLAS tracking needs a distinct point-light BLAS for each frame
    // parity. A cloned TLAS stores BLAS references, so updating one shared
    // light BLAS in place would also mutate the geometry seen through the
    // supposedly historical TLAS.
    std::array<std::optional<bottom_level_acceleration_structure>, 2>
        light_blas;
    gpu_buffer light_aabb_buffer;

    //==========================================================================
    // Mesh stuff
    //==========================================================================

    // For acceleration structures, instances are grouped by which ones go into
    // the same BLAS. If two groups share the same ID, they will have the same
    // acceleration structure as well, but are inserted as separate TLAS
    // instances still.
    struct instance_group
    {
        uint64_t id = 0;
        size_t size = 0;
        bool static_mesh = false;
        bool static_transformable = false;
    };

    struct pre_transformed_data
    {
        uint32_t count = 0;
        vkm<vk::Buffer> buf;
    };
    per_device<pre_transformed_data> pre_transformed_vertices;
    struct blas_info
    {
        // If track_prev_tlas = false or the BLAS is static, only blas[0] is in
        // use. Otherwise, it's a ping-pong buffer.
        std::optional<bottom_level_acceleration_structure> blas[2];
    };
    std::unordered_map<uint64_t, blas_info> blas_cache;
    std::vector<instance> instances;
    struct instance_identity
    {
        const material* mat;
        const mesh* m;
        const model* mod;
    };
    // The temporal matcher only needs identities from the preceding traversal;
    // copying complete instance matrices here made static-scene updates O(N)
    // with a needlessly large constant.
    std::vector<instance_identity> previous_instance_identities;
    std::vector<instance_group> group_cache;
    blas_strategy group_strategy;

    bool refresh_instance_cache(bool* render_state_changed = nullptr);
    void ensure_blas();
    void assign_group_cache(
        uint64_t id,
        bool static_mesh,
        bool static_transformable,
        entity object_index,
        entity& last_object_index
    );
    bool reserve_pre_transformed_vertices(size_t max_vertex_count);
    void clear_pre_transformed_vertices();
    bool update_temporal_tables(uint32_t frame_index);

    //==========================================================================
    // Shadow map stuff.
    //==========================================================================
    // The scene_stage acts as the owner of these as they're
    // scene-wide GPU assets, but they're updated by shadow_map_stage. If the
    // scene specifies no shadow maps, these won't exist either.
    size_t total_shadow_map_count;
    size_t total_cascade_count;
    size_t shadow_map_range;
    size_t shadow_map_cascade_range;
    std::unordered_map<const light*, size_t /*index*/> shadow_map_indices;
    std::vector<shadow_map_instance> shadow_maps;
    std::unique_ptr<atlas> shadow_atlas;

    bool update_shadow_map_params();
    int get_shadow_map_index(const light* l);

    //==========================================================================
    // Scene resources
    //==========================================================================
    // Previous values for camera uniform data are tracked here for temporal
    // algorithms.
    std::vector<uint8_t> old_camera_data;

    sampler_table s_table;
    gpu_buffer instance_data;
    gpu_buffer scene_metadata;
    gpu_buffer directional_light_data;
    gpu_buffer point_light_data;
    gpu_buffer tri_light_data;
    gpu_buffer sh_grid_data;
    gpu_buffer shadow_map_data;
    gpu_buffer camera_data;

    sampler envmap_sampler;
    sampler shadow_sampler;
    sampler sh_grid_sampler;
    // Offsets and sizes to the camera uniform buffer.
    std::vector<std::pair<size_t, size_t>> camera_data_offsets;
    std::unordered_map<sh_grid*, texture> sh_grid_textures;

    std::optional<top_level_acceleration_structure> tlas;
    std::optional<top_level_acceleration_structure> prev_tlas;
    std::optional<event_subscription> events[10];

    sampler brdf_integration_sampler;
    texture brdf_integration;
    texture noise_vector_2d;
    texture noise_vector_3d;

    // Temporal tables
    std::vector<uint32_t> backward_instance_ids;
    std::vector<uint32_t> forward_instance_ids;
    std::vector<uint32_t> backward_point_light_ids;
    std::vector<uint32_t> forward_point_light_ids;
    // CPU copies are retained only to detect radiance changes for accumulation;
    // previous-frame shader data is copied directly between GPU buffers.
    std::vector<uint8_t> previous_point_light_entries;
    std::vector<uint8_t> next_point_light_entries;
    size_t prev_instance_count;
    size_t prev_point_light_count;
    // Descriptor ranges for the four temporal ID maps and the previous-light
    // buffer. gpu_buffer::resize() reports only reallocations, while a Vulkan
    // storage-buffer array length also changes when the logical range changes
    // inside an existing allocation.
    std::array<size_t, 5> temporal_descriptor_sizes{};

    gpu_buffer temporal_tables;
    gpu_buffer prev_point_light_data;

    //==========================================================================
    // Descriptor sets
    //==========================================================================
    descriptor_set scene_desc;
    descriptor_set scene_raster_desc;
    descriptor_set temporal_tables_desc;

    //==========================================================================
    // Pipelines
    //==========================================================================
    push_descriptor_set skinning_desc;
    per_device<compute_pipeline> skinning;
    per_device<compute_pipeline> extract_tri_lights;
    push_descriptor_set pre_transform_desc;
    per_device<compute_pipeline> pre_transform;

    options opt;
    timer stage_timer;
};

}

#endif
