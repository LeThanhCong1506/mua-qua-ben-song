Shader "BenSong/Shot Glint"
{
    Properties
    {
        [HideInInspector] _MotionAt720 ("View motion", Vector) = (0,0,0,0)
        [HideInInspector] _Stroke ("Exposure stroke", Float) = 0
    }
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

            CBUFFER_START(UnityPerMaterial)
                float4 _MotionAt720;
                float _Stroke;
            CBUFFER_END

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
                float2 smear = _MotionAt720.xy;
                float2 axis = smear * rsqrt(max(dot(smear, smear), .0001));
                float projectedExtent = dot(o.uv, axis);
                o.positionCS.xy += smear * projectedExtent * o.positionCS.w / 720.0
                                 * float2(_ScreenSize.y / _ScreenSize.x, _ProjectionParams.x);
                o.color = color;
                return o;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                if (_Stroke > .5)
                {
                    half crossSection = 1 - smoothstep(.12, 1.0, abs(input.uv.y));
                    half ends = 1 - smoothstep(.82, 1.0, abs(input.uv.x));
                    return half4(input.color.rgb * 3.8, input.color.a * crossSection * ends);
                }
                half radius = dot(input.uv, input.uv);
                half core = 1 - smoothstep(.035, .46, radius);
                half opacity = 1 - smoothstep(.07, 1.0, radius);
                return half4(input.color.rgb * (2.6 + 6.8 * core), input.color.a * opacity);
            }
            ENDHLSL
        }
    }
}
