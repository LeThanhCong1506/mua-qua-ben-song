Shader "BenSong/Surface mark"
{
    SubShader
    {
        Tags { "RenderPipeline"="HDRenderPipeline" "Queue"="Transparent-10" "RenderType"="Transparent" }
        Pass
        {
            Tags { "LightMode"="ForwardOnly" }
            Blend DstColor Zero
            ColorMask RGB
            Cull Off
            ZWrite Off
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
            #include "Packages/com.unity.render-pipelines.high-definition/Runtime/ShaderLibrary/ShaderVariables.hlsl"
            struct Varyings { float4 positionCS : SV_POSITION; float2 uv : TEXCOORD0; };
            Varyings Vert(float3 position : POSITION, float2 uv : TEXCOORD0)
            {
                Varyings o;
                o.positionCS = TransformWorldToHClip(TransformObjectToWorld(position));
                o.uv = uv * 2 - 1;
                return o;
            }
            float4 Frag(Varyings i) : SV_Target
            {
                float2 p = i.uv;
                float r = length(p) + .07*sin(11*p.y+4*p.x) + .055*cos(13*p.x);
                float pigment = .57*(1-smoothstep(.11,.56,r)) + .17*(1-smoothstep(.44,.94,r));
                return float4((1-pigment).xxx,1);
            }
            ENDHLSL
        }
    }
}
