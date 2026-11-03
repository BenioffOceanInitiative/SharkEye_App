// Resolves the results and model directories per platform (utility.get_results_dir /
// resource_path equivalents).
#pragma once

#include <QString>

namespace paths {

// Dev builds: <repo>/results (same as the Python app). Bundled/installed builds: the
// per-user app data dir (iPad: the app sandbox Documents, exposed to the Files app).
QString resultsDir();
// Where yolo.onnx / sam_vit_b_{encoder,decoder}.onnx live: $SHARKEYE_MODELS_DIR, then
// <bundle>/Resources/models, then <repo>/flutter_migration/models, then <app data>/models.
QString modelsDir();
QString appDataDir();
QString sampleVideoPath();  // "" if not found
bool isDevTree();

}  // namespace paths
