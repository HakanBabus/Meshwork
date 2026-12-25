// Runs the official Khronos glTF validator on the given files and prints one JSON line per file.
// Usage: node validate_gltf.cjs a.glb b.gltf      (npm install gltf-validator, then set NODE_PATH to its node_modules)
const fs = require("fs");
const validator = require("gltf-validator");

(async () => {
  for (const file of process.argv.slice(2)) {
    const report = await validator.validateBytes(new Uint8Array(fs.readFileSync(file)), { maxIssues: 1000 });
    const { numErrors, messages } = report.issues;
    const seen = {};
    for (const m of messages) if (m.severity <= 1) (seen[m.code] ??= `${m.message} ${m.pointer}`);
    console.log(JSON.stringify({ file, errors: numErrors, issues: seen }));
  }
})();
