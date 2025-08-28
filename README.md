# ダンス解析Webアプリ（MoveNet MultiPose）

## セットアップ手順

1. Viteプロジェクト初期化済み
2. 必要パッケージ（TensorFlow.js, pose-detection）インストール済み
3. `index.html`と`main.js`で基本構成
4. 開発サーバー起動：

```
npm run dev
```

## main.jsでのimport例
```js
import * as tf from '@tensorflow/tfjs';
import * as posedetection from '@tensorflow-models/pose-detection';
```

## index.htmlでのJS読み込み例
```html
<script type="module" src="/main.js"></script>
```
