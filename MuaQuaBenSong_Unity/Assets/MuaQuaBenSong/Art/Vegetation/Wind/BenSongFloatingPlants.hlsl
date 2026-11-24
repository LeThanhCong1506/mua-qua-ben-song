#ifndef BEN_SONG_FLOATING_PLANTS_INCLUDED
#define BEN_SONG_FLOATING_PLANTS_INCLUDED

// Evaluate both long waves at the rosette pivot so leaves, stems and flowers ride together.
float3 BenSongFloatingPlantOffsetWS(float3 vertexOS, float3 worldPosition, float3 worldPivot, float seconds)
{
    float2 position = worldPivot.xz;
    float2 phase = float2(dot(position, float2(1.45, .49)) - 1.10 * seconds,
                          dot(position, float2(-.62, 1.89)) - 1.45 * seconds);
    float2 waveSin, waveCos;
    sincos(phase, waveSin, waveCos);
    float heave = dot(waveSin, float2(.012, .005));
    float2 slope = .012 * waveCos.x * float2(1.45, .49)
                 + .005 * waveCos.y * float2(-.62, 1.89);
    float3 arm = worldPosition - worldPivot;
    float2 drift = .006 * waveCos.x * float2(.95, .32) + .003 * waveCos.y * float2(-.31, .95);
    // Small-angle rigid roll and pitch follow the local tangent of the swell.
    float2 horizontal = drift - arm.y * slope;
    return float3(horizontal.x, heave + dot(arm.xz, slope), horizontal.y);
}

#endif
