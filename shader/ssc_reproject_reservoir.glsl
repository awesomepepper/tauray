#ifdef SSC_PARALLEL_SPATIAL
layout(binding = 18, set = 0, rg32ui) uniform readonly uimage2D previous_refresh;
#include "ssc_reservoir_address.glsl"
#endif
const uint SSC_RESTIR_POINT_LIGHT_ID = 0xFFFFFFFEu;
const uint SSC_RESTIR_UNCONNECTED_ID = 0xFFFFFFFAu;

ivec2 ssc_reservoir_atlas_coord(ivec3 coordinate)
{
    uint columns = max(control.reservoir_atlas_columns, 1u);
    uint slot = uint(coordinate.z);
    return coordinate.xy + ivec2(
        int((slot % columns) * control.display_size.x),
        int((slot / columns) * control.display_size.y)
    );
}

ivec2 ssc_history_address(ivec3 source_coord)
{
    ivec2 source_atlas = ssc_reservoir_atlas_coord(source_coord);
#ifdef SSC_PARALLEL_SPATIAL
    uvec2 refresh = imageLoad(previous_refresh, source_coord.xy).xy;
    uint bit = 1u << source_coord.z;
    if((refresh.x & bit) != 0u)
        source_atlas = ssc_spatial_address(source_atlas, ssc_refresh_index(refresh, bit));
#endif
    return source_atlas;
}

bool ssc_map_temporal_reservoir(
    ivec3 source_coord,
    out ivec2 source_atlas,
    out uvec4 mapped_reconnection
){
    source_atlas = ssc_history_address(source_coord);
    uvec4 ris = imageLoad(RESERVOIR_RIS(in, source_atlas));
    float ucw = uintBitsToFloat(ris.y);
    mapped_reconnection = imageLoad(
        RESERVOIR_RECONNECTION(in, source_atlas)
    );
    // Null and terminal reservoirs carry no persistent scene identifier.
    if(!(ucw > 0.0f) || isnan(ucw) || isinf(ucw))
        return true;

    uint id = mapped_reconnection.z;
    if(id == SSC_RESTIR_POINT_LIGHT_ID)
    {
        uint light_id = mapped_reconnection.w;
        if(light_id >= point_light_forward_map.array.length())
            return false;
        light_id = point_light_forward_map.array[light_id];
        if(light_id == SSC_INVALID_ID)
            return false;
        mapped_reconnection.w = light_id;
    }
    else if(id < SSC_RESTIR_UNCONNECTED_ID)
    {
        if(id >= instance_forward_map.array.length())
            return false;
        id = instance_forward_map.array[id];
        if(id == SSC_INVALID_ID)
            return false;
        mapped_reconnection.z = id;
    }
    return true;
}

void ssc_copy_temporal_reservoir(
    ivec3 source_coord,
    ivec2 source_atlas,
    ivec3 destination_coord,
    uvec4 mapped_reconnection
){
    ivec2 destination_atlas =
        ssc_reservoir_atlas_coord(destination_coord);
    imageStore(
        RESERVOIR_RIS(out, destination_atlas),
        imageLoad(RESERVOIR_RIS(in, source_atlas))
    );
    imageStore(
        RESERVOIR_RECONNECTION(out, destination_atlas),
        mapped_reconnection
    );
    imageStore(
        RESERVOIR_RADIANCE(out, destination_atlas),
        imageLoad(RESERVOIR_RADIANCE(in, source_atlas))
    );
    imageStore(
        RESERVOIR_SEEDS(out, destination_atlas),
        imageLoad(RESERVOIR_SEEDS(in, source_atlas))
    );
#ifdef SSC_RESTIR_AGE_TELEMETRY
    imageStore(
        dst_last_reservoir_update_frame,
        destination_coord,
        imageLoad(src_last_reservoir_update_frame, source_coord)
    );
#endif
}
