using UnityEngine;

// The river, paddies and six puddles share one small animated slope texture.
// All lighting, cast shadows and environment reflections still come from HDRP/Lit.
public sealed class BenSongWaterMotion : MonoBehaviour
{
    public Shader rippleShader;
    public Texture2D currents;
    public Material[] surfaces;
    [SerializeField, Range(0f, 2f)] float currentSpeed = 1f;
    static readonly int Detail = Shader.PropertyToID("_DetailMap");
    static readonly int LongDrift = Shader.PropertyToID("_LongDrift");
    static readonly int FineDrift = Shader.PropertyToID("_FineDrift");
    RenderTexture ripples;
    Material animator;
    Texture[] stills;
    double nextUpdate;

    void OnEnable()
    {
        if (!rippleShader || !currents || surfaces == null || surfaces.Length == 0) return;
        animator = new Material(rippleShader) { hideFlags = HideFlags.HideAndDontSave };
        ripples = new RenderTexture(384, 384, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear)
        {
            name = "Gợn nước hai luồng",
            filterMode = FilterMode.Trilinear,
            wrapMode = TextureWrapMode.Repeat,
            anisoLevel = 4,
            useMipMap = true,
            autoGenerateMips = true
        };
        ripples.Create();
        SampleTime(0);
        stills = new Texture[surfaces.Length];
        for (int i = 0; i < surfaces.Length; ++i)
        {
            stills[i] = surfaces[i].GetTexture(Detail);
            surfaces[i].SetTexture(Detail, ripples);
        }
        nextUpdate = 0;
    }

    void Update()
    {
        double now = Time.timeAsDouble;
        if (now < nextUpdate || !ripples) return;
        SampleTime((float)now);
        nextUpdate = now + 1d / 30d;
    }

    void SampleTime(float seconds)
    {
        if (!animator) return;
        float t = seconds * currentSpeed;
        animator.SetVector(LongDrift, new Vector4(Mathf.Repeat(.089f*t, 1), Mathf.Repeat(.023f*t, 1), 0, 0));
        animator.SetVector(FineDrift, new Vector4(Mathf.Repeat(-.032f*t, 1), Mathf.Repeat(.051f*t, 1), 0, 0));
        var previousTarget = RenderTexture.active;
        Graphics.Blit(currents, ripples, animator);
        RenderTexture.active = previousTarget;
    }

    void OnDisable()
    {
        if (stills != null)
            for (int i = 0; i < surfaces.Length; ++i)
                if (surfaces[i] && surfaces[i].GetTexture(Detail) == ripples)
                    surfaces[i].SetTexture(Detail, stills[i]);
        if (ripples) { ripples.Release(); Destroy(ripples); }
        if (animator) Destroy(animator);
        stills = null;
    }
}
