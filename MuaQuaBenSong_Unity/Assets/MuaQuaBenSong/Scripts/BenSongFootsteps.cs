using UnityEngine;

// Cadence uses horizontal distance actually travelled, including collision response.
internal sealed class BenSongFootsteps
{
    public enum Surface { Dirt, Grass, Wood, Water }

    readonly AudioSource source;
    readonly AudioClip[][] clips = new AudioClip[4][];
    readonly int[] next = new int[4];
    readonly System.Random variation = new(1653);
    float distance;

    public BenSongFootsteps(GameObject listener)
    {
        source = listener.AddComponent<AudioSource>();
        source.playOnAwake = false;
        source.spatialBlend = 0f;
        source.volume = .58f;
        for (int i = 0; i < clips.Length; i++)
        {
            var surface = (Surface)i;
            clips[i] = new AudioClip[surface == Surface.Water ? 2 : 3];
            for (int j = 0; j < clips[i].Length; j++)
                clips[i][j] = Resources.Load<AudioClip>($"BenSongFootsteps/{surface}{j}");
        }
    }

    public void Reset()
    {
        distance = 0f;
        if (source && source.isPlaying) source.Stop();
    }

    public void Travel(BenSongPlayerWorld world, Vector3 feet, float metres, float landing,
        bool grounded, bool sliding, bool sprinting, XemBenSong.Stance stance)
    {
        if (!grounded || sliding || stance == XemBenSong.Stance.Prone)
        {
            distance = 0f;
            return;
        }
        bool landed = landing > 3.5f;
        distance += metres;
        float spacing = sprinting ? 1.70f : stance == XemBenSong.Stance.Crouched ? 1.03f : 1.32f;
        if (!landed && distance < spacing) return;
        distance = landed ? 0f : Mathf.Repeat(distance, spacing);
        int index = (int)(world ? world.FootSurface(feet) : Surface.Dirt);
        var samples = clips[index];
        var clip = samples[next[index]];
        next[index] = (next[index] + variation.Next(1, samples.Length)) % samples.Length;
        if (!clip) return;
        float level = landed ? Mathf.Lerp(.65f, 1f, Mathf.InverseLerp(3.5f, 10f, landing)) :
            sprinting ? .68f : stance == XemBenSong.Stance.Crouched ? .26f : .49f;
        source.pitch = (landed ? .89f : .98f) + .06f * (float)variation.NextDouble();
        source.PlayOneShot(clip, level * (.94f + .06f * (float)variation.NextDouble()));
    }
}
