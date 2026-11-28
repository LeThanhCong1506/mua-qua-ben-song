Shader "BenSong/Shot Glint"
{
    SubShader
    {
        Tags { "RenderPipeline"="HDRenderPipeline" "RenderType"="Transparent" "Queue"="Transparent+10" }
        Pass
        {
            Name "Glint"
            Tags { "LightMode"="ForwardOnly" }
            Blend SrcAlpha One
            ColorMask RGB
            Cull Off
            ZWrite Off
            ZTest LEqual

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
            #include "Packages/com.unity.render-pipelines.high-definition/Runtime/ShaderLibrary/ShaderVariables.hlsl"

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                half4 color : COLOR;
            };

            Varyings Vert(float3 position : POSITION, float2 uv : TEXCOORD0, half4 color : COLOR)
            {
                Varyings o;
                o.positionCS = TransformWorldToHClip(TransformObjectToWorld(position));
                o.uv = uv * 2 - 1;
                o.color = color;
                return o;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                half radius = dot(input.uv, input.uv);
                half opacity = 1 - smoothstep(.07, 1.0, radius);
                return half4(input.color.rgb * 3.0, input.color.a * opacity);
            }
            ENDHLSL
        }
    }
}
