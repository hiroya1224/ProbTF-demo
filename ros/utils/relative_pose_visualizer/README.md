# 相対座標変換の分布ビューア

`probtf_msgs/ProbabilisticTransformStamped` を購読し、指定した辺を親フレームの座標で表示します。

```bash
catkin build relative_pose_visualizer
source devel/setup.bash
rosrun relative_pose_visualizer relative_pose_visualizer.py \
  _topic:=/link_pose/links/link_1/probtf \
  _parent_frame:=joint1_child_imu _child_frame:=joint2_parent_imu
```

入力トピックの既定値は `/probtf` です。フレーム指定を省くと、入力トピックの最新の辺を表示します。
MatplotlibのGUIバックエンドを使います。実行するPython環境にはProbTF、NumPy、SciPy、Matplotlibが必要です。

- 左の球面では、受信した方位分布から得た子フレームの軸方向をRGBで表示します。矢印は最大重み成分のモードで、Binghamの固有値差と四元数も確認できます。標本化には既存のC++ Binghamサンプラを使います。
- 右の上段にXY・YZ・ZXの周辺密度、下段にX・Y・Zの周辺密度を表示します。並進の単位はmmです。条件付きGaussianを座標平面・軸に射影し、方位依存の平均がある場合は、受信したBinghamの標本で周辺化します。複数成分には受信した混合重みを使います。
- 球面はXYZを1:1:1で表示します。XY・YZ・ZXでは縦横で同じ距離スケールを使い、3図の範囲幅を揃えます。
- 面積・長さに対する密度を持たない退化Gaussianは、対応する線分や点で支持を表示します。

ROSからは最新の一件を受け取り、描画に必要な計算はワーカーで行います。ウィンドウ上部のスタンプは受信した変換の取得時刻です。
