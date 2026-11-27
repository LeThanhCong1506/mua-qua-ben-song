using UnityEngine;

// Cadence follows actual movement, so walking into a wall never loops the wading sounds.
internal sealed class BenSongFootsteps
{
    public enum Surface { Dirt, Grass, Wood, Water, Skim, Wade }

    readonly AudioSource source;
    readonly AudioLowPassFilter submerged;
    readonly AudioClip[][] clips = new AudioClip[6][];
    readonly AudioClip lift;
    readonly int[] next = new int[6];
    readonly System.Random variation = new(1653);
    float distance;
    bool initialized, wet;

    public BenSongFootsteps(GameObject listener)
    {
        var foley = new GameObject("Bước chân và nước");
        foley.transform.SetParent(listener.transform, false);
        source = foley.AddComponent<AudioSource>();
        source.playOnAwake = false;
        source.spatialBlend = 0f;
        source.volume = .45f;
        submerged = foley.AddComponent<AudioLowPassFilter>();
        submerged.lowpassResonanceQ = 1f;
        submerged.enabled = false;
        for (int i = 0; i < clips.Length; i++)
        {
            var surface = (Surface)i;
            clips[i] = new AudioClip[surface == Surface.Water || surface == Surface.Skim ? 2 : 3];
            for (int j = 0; j < clips[i].Length; j++)
                clips[i][j] = Resources.Load<AudioClip>($"BenSongFootsteps/{surface}{j}");
        }
        lift = Resources.Load<AudioClip>("BenSongFootsteps/WaterLift");
    }

    public void Reset()
    {
        distance = 0f;
        initialized = wet = false;
        submerged.enabled = false;
        source.Stop();
    }

    void Play(Surface surface, float gain)
    {
        if (gain < .01f) return;
        int i = (int)surface;
        var samples = clips[i];
        var clip = samples[next[i]];
        next[i] = (next[i] + variation.Next(1, samples.Length)) % samples.Length;
        if (clip) source.PlayOneShot(clip, gain);
    }

    public void Travel(BenSongPlayerWorld world, Vector3 feet, float metres, float landing,
        bool grounded, bool sliding, bool sprinting, XemBenSong.Stance stance, float eyeHeight)
    {
        float waterLevel = world ? world.WaterLevel(feet) : float.NegativeInfinity;
        float depth = world ? world.ContactDepth(feet, waterLevel, grounded) : 0f;
        float earDepth = waterLevel - (feet.y + eyeHeight);
        submerged.enabled = earDepth > 0f;
        if (submerged.enabled)
            submerged.cutoffFrequency = Mathf.Lerp(16000f, 1100f, Mathf.SmoothStep(0f, 1f, earDepth / .15f));

        bool inWater = depth > (wet ? .002f : .009f);
        bool crossing = initialized && wet != inWater;
        initialized = true;
        wet = inWater;
        bool landed = grounded && landing > 3.5f;
        float level = landed ? Mathf.Lerp(.65f, 1f, Mathf.InverseLerp(3.5f, 10f, landing)) :
            sprinting ? .68f : stance == XemBenSong.Stance.Crouched ? .26f : .49f;

        if (crossing)
        {
            distance = 0f;
            source.pitch = .98f + .05f * (float)variation.NextDouble();
            if (wet) Play(depth < .09f && landing < 2.7f ? Surface.Skim : Surface.Water, level);
            else if (lift) source.PlayOneShot(lift, level * .72f);
            return;
        }
        if (!grounded || sliding || stance == XemBenSong.Stance.Prone)
        {
            distance = 0f;
            return;
        }
        distance += metres;
        float spacing = sprinting ? 1.70f : stance == XemBenSong.Stance.Crouched ? 1.03f : 1.32f;
        if (!landed && distance < spacing) return;
        distance = landed ? 0f : Mathf.Repeat(distance, spacing);
        var ground = world ? world.FootSurface(feet) : Surface.Dirt;
        source.pitch = (landed ? .89f : .98f) + .06f * (float)variation.NextDouble();
        level *= .94f + .06f * (float)variation.NextDouble();
        if (!wet || ground == Surface.Wood)
        {
            Play(ground, level);
            return;
        }

        // The shoe contacts earth in a thin film. Splash gives way to a longer,
        // lower slosh as the water covers the ankles and then the calves.
        float ankle = Mathf.InverseLerp(.035f, .16f, depth);
        float wading = Mathf.InverseLerp(.15f, .52f, depth);
        Play(ground, level * .68f * (1f - ankle));
        Play(Surface.Skim, level * (1f - ankle));
        Play(Surface.Water, level * ankle * (1f - wading));
        Play(Surface.Wade, level * wading);
    }
}
