// The scheduler reserves one contiguous range per pixel, in ascending slot order.
uint ssc_refresh_index(uvec2 refresh, uint bit)
{
    return refresh.y + bitCount(refresh.x & (bit - 1u));
}

ivec2 ssc_work_coord(uint item)
{
    return ivec2(item % SSC_RESERVOIR_WIDTH, item / SSC_RESERVOIR_WIDTH);
}

ivec2 ssc_spatial_address(ivec2 slot_coord, uint item)
{
    if(item >= SSC_DENSE_RESERVOIR_CAPACITY)
        return slot_coord;
    return ssc_work_coord(item) + ivec2(0, SSC_RESERVOIR_SLOT_HEIGHT);
}
