// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 dogfooter and contributors
// Adds the face.csv of Video to Animation to an animation clip, for a character that has the 52 ARKit blend shapes.
// Put this file in a folder named Editor inside Assets, then open Tools > Video to Animation > Add Face to Clip.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace VideoToAnimation
{
    public class FaceToClip : EditorWindow
    {
        [SerializeField] GameObject character;
        [SerializeField] AnimationClip clip;
        [SerializeField] TextAsset csv;
        string said = "";

        [MenuItem("Tools/Video to Animation/Add Face to Clip")]
        static void Open() => GetWindow<FaceToClip>("Add Face to Clip");

        void OnGUI()
        {
            character = (GameObject)EditorGUILayout.ObjectField("Character", character, typeof(GameObject), true);
            clip = (AnimationClip)EditorGUILayout.ObjectField("Clip", clip, typeof(AnimationClip), false);
            csv = (TextAsset)EditorGUILayout.ObjectField("Face CSV", csv, typeof(TextAsset), false);
            using (new EditorGUI.DisabledScope(!character || !clip || !csv))
                if (GUILayout.Button("Make Clip")) Save();
            if (said != "") EditorGUILayout.HelpBox(said, MessageType.Info);
        }

        void Save()
        {
            var made = Make(character, clip, csv.text, out int shapes);
            if (shapes == 0)
            {
                DestroyImmediate(made);
                said = "This character has no blend shapes with the ARKit names, such as eyeBlinkLeft or jawOpen.";
                return;
            }
            string folder = Path.GetDirectoryName(AssetDatabase.GetAssetPath(csv));
            string path = AssetDatabase.GenerateUniqueAssetPath(folder + "/" + made.name + ".anim");
            AssetDatabase.CreateAsset(made, path);
            EditorGUIUtility.PingObject(made);
            said = path + "\n" + shapes + " blend shapes";
        }

        /// A copy of `body` that also moves the face of `character`. `shapes`: how many of its blend shapes were found in the CSV.
        public static AnimationClip Make(GameObject character, AnimationClip body, string csv, out int shapes)
        {
            var animator = character.GetComponentInChildren<Animator>(true);
            var root = animator ? animator.transform : character.transform;
            var rows = Read(csv, out var columns);
            var bindings = new List<EditorCurveBinding>();
            var curves = new List<AnimationCurve>();
            foreach (var skin in root.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var mesh = skin.sharedMesh;
                for (int i = 0; mesh && i < mesh.blendShapeCount; i++)
                {
                    string shape = mesh.GetBlendShapeName(i), plain = Plain(shape);
                    string column = columns.Keys.FirstOrDefault(name => plain.EndsWith(name));
                    if (column == null) continue;
                    float full = mesh.GetBlendShapeFrameWeight(i, mesh.GetBlendShapeFrameCount(i) - 1);
                    bindings.Add(EditorCurveBinding.FloatCurve(AnimationUtility.CalculateTransformPath(skin.transform, root),
                                                               typeof(SkinnedMeshRenderer), "blendShape." + shape));
                    curves.Add(Curve(rows, columns[column], full, body.frameRate));
                }
            }
            var made = Instantiate(body);
            made.name = body.name + " with face";
            made.hideFlags = HideFlags.None;                            // a clip inside an FBX cannot be edited
            AnimationUtility.SetEditorCurves(made, bindings.ToArray(), curves.ToArray());
            shapes = bindings.Count;
            return made;
        }

        static List<float[]> Read(string csv, out Dictionary<string, int> columns)
        {
            var lines = csv.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
            var names = lines[0].Split(',');
            columns = new Dictionary<string, int>();
            for (int i = 2; i < names.Length; i++)                      // after the time code and the number of columns
                if (!names[i].EndsWith("Yaw") && !names[i].EndsWith("Pitch") && !names[i].EndsWith("Roll"))
                    columns[Plain(names[i])] = i;
            return lines.Skip(1).Select(line => line.Split(',').Select((text, i) =>
                i < 2 ? 0 : float.Parse(text, CultureInfo.InvariantCulture)).ToArray()).ToList();
        }

        /// "Face.eyeBlink_L" and "EyeBlinkLeft" are the same shape.
        static string Plain(string name)
        {
            name = name.Trim().ToLowerInvariant();
            if (name.EndsWith("_l") || name.EndsWith(".l")) name = name.Substring(0, name.Length - 2) + "left";
            if (name.EndsWith("_r") || name.EndsWith(".r")) name = name.Substring(0, name.Length - 2) + "right";
            return name.Replace("_", "");
        }

        static AnimationCurve Curve(List<float[]> rows, int column, float full, float rate)
        {
            var keys = new Keyframe[rows.Count];
            for (int i = 0; i < keys.Length; i++)
            {
                float here = rows[i][column] * full;
                float before = i > 0 ? (here - rows[i - 1][column] * full) * rate : 0;
                float after = i < keys.Length - 1 ? (rows[i + 1][column] * full - here) * rate : 0;
                keys[i] = new Keyframe(i / rate, here, before, after);
            }
            return new AnimationCurve(keys);
        }
    }
}
