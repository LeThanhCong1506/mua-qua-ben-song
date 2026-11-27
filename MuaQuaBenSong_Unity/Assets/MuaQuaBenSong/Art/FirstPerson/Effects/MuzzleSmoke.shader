Shader "BenSong/First Person Smoke"
{
    Properties
    {
        [NoScaleOffset] _Density ("Wisp density", 2D) = "white" {}
    }
    SubShader
    {
        Tags { "RenderPipeline"="HDRenderPipeline" "RenderType"="Transparent" "Queue"="Transparent" }
        Pass
        {
            Name "Smoke"
            Tags { "LightMode"="ForwardOnly" }
            Blend SrcAlpha OneMinusSrcAlpha
            ColorMask RGB
            Cull Off
            ZWrite Off
            ZTest LEqual

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
            #include "Packages/com.unity.render-pipelines.high-definition/Runtime/ShaderLibrary/ShaderVariables.hlsl"

            TEXTURE2D(_Density);
            SAMPLER(sampler_Density);

            struct Attributes
            {
                float3 position : POSITION;
                float2 uv : TEXCOORD0;
                float4 color : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 uvAndBlend : TEXCOORD0;
                half4 color : COLOR;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes input)
            {
                UNITY_SETUP_INSTANCE_ID(input);
                Varyings output;
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionCS = TransformWorldToHClip(TransformObjectToWorld(input.position));
                output.uvAndBlend = float3(input.uv, 0.5 + 0.5 * sin(_TimeParameters.x * 0.95));
                output.color = input.color;
                return output;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                // Two slightly different curls share a texture lookup as the smoke disperses.
                half2 masks = SAMPLE_TEXTURE2D(_Density, sampler_Density, input.uvAndBlend.xy).rg;
                half density = lerp(masks.r, masks.g, input.uvAndBlend.z);
                return half4(input.color.rgb, input.color.a * density);
            }
            ENDHLSL
        }
    }
}
