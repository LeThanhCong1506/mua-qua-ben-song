Shader "Hidden/BenSong/RiverRipple"
{
    Properties { _MainTex ("Current slopes", 2D) = "gray" {} }
    SubShader
    {
        Tags { "RenderPipeline"="HDRenderPipeline" }
        Pass
        {
            ZTest Always ZWrite Off Cull Off
            CGPROGRAM
            #pragma vertex vert_img
            #pragma fragment frag
            #include "UnityCG.cginc"
            sampler2D _MainTex;
            float2 _LongDrift, _FineDrift;
            half4 frag(v2f_img input) : SV_Target
            {
                half2 a = tex2D(_MainTex, input.uv + _LongDrift).rg;
                half2 b = tex2D(_MainTex, input.uv + _FineDrift).ba;
                half2 slope = (a + b - 1.0h) * .625h;
                // Native HDRP/Lit's packed detail normal stores Y in G, X in A.
                return half4(.5h, .5h + .5h * slope.y, .5h, .5h + .5h * slope.x);
            }
            ENDCG
        }
    }
}
