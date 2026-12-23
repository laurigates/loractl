//! `just test-cuda` and `just test-wgpu` name the test files they build, so a GPU
//! test in a file they do not name would never run. This fails instead.

use std::path::Path;

/// The one command line of a justfile recipe.
fn recipe_command<'a>(justfile: &'a str, recipe: &str) -> &'a str {
    let header = format!("\n{recipe}:\n");
    let body = justfile.find(&header).expect("the recipe exists") + header.len();
    justfile[body..].lines().next().unwrap()
}

#[test]
fn every_gpu_test_is_built_and_selected_by_its_recipe() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let justfile = std::fs::read_to_string(root.join("../../justfile")).unwrap();
    let mut checked = 0;
    for entry in std::fs::read_dir(root.join("tests")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let source = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = source.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            for backend in ["cuda", "wgpu"] {
                let recipe = format!("test-{backend}");
                if !(line.starts_with("#[ignore") && line.contains(&format!("just {recipe}"))) {
                    continue;
                }
                let command = recipe_command(&justfile, &recipe);
                assert!(
                    command.contains(&format!("--test {stem} ")),
                    "`just {recipe}` does not build {stem}: {command}"
                );
                let name = lines[i..].iter().find(|l| l.starts_with("fn ")).unwrap();
                assert!(
                    name.contains(backend),
                    "`just {recipe}` selects tests by the word {backend}: {name}"
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 10, "only {checked} GPU tests found");
}
