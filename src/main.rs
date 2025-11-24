use clap::Parser;
use rand::seq::SliceRandom;
use rand::thread_rng;
use std::fs;
use std::path::{Path, PathBuf};
use ndarray::Array2;
use ndarray_npy::WriteNpyExt;
use std::fs::File;
use std::io::{self, BufReader, Read};

/// Command-line arguments for preprocessing.
#[derive(Parser, Debug)]
#[command(name = "preprocess", about = "Preprocess VStego800K .g729a files")]
struct Args {
    /// Limit the number of training files (cover and stego separately).
    #[arg(long, default_value_t = 0)]
    limit_train: usize,
    /// Limit the number of testing files (total, split between cover and stego).
    #[arg(long, default_value_t = 0)]
    limit_test: usize,
    /// Batch size for processing files.
    #[arg(long, default_value_t = 1)]
    batch_size: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    // Base directories for raw and preprocessed data.
    let raw_dir = Path::new("data_raw");
    let out_dir = Path::new("data_preprocessed");

    // Initialize RNG for random sampling.
    let mut rng = thread_rng();

    // Helper: list all .g729a files in a directory.
    let list_g729a = |dir: &Path| -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
        let mut files = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) == Some("g729a") {
                files.push(path);
            }
        }
        Ok(files)
    };

    // === Training set ===
    let mut train_cover = list_g729a(&raw_dir.join("train/g729a_0"))?;
    let mut train_stego = list_g729a(&raw_dir.join("train/g729a_Steg"))?;
    // Apply --limit-train if specified: shuffle and truncate each list.
    if args.limit_train > 0 {
        let max_train = args.limit_train;
        train_cover.shuffle(&mut rng);
        train_stego.shuffle(&mut rng);
        train_cover.truncate(max_train.min(train_cover.len()));
        train_stego.truncate(max_train.min(train_stego.len()));
    }

    // === Testing set ===
    let mut test_cover = list_g729a(&raw_dir.join("test/g729a_0"))?;
    let mut test_stego = list_g729a(&raw_dir.join("test/g729a_Steg"))?;
    // Apply --limit-test if specified: split limit between cover and stego.
    if args.limit_test > 0 {
        let half = args.limit_test / 2;
        let other_half = args.limit_test - half;
        test_cover.shuffle(&mut rng);
        test_stego.shuffle(&mut rng);
        test_cover.truncate(half.min(test_cover.len()));
        test_stego.truncate(other_half.min(test_stego.len()));
    }

    // Function to process and save a list of files in batches.
    let process_files = |files: &[PathBuf]| -> Result<(), Box<dyn std::error::Error>> {
        for chunk in files.chunks(args.batch_size) {
            for path in chunk {
                let rel_path = path.strip_prefix(raw_dir)?;
                let mut out_path = out_dir.join(rel_path);
                out_path.set_extension("npy");

                if let Some(parent) = out_path.parent() {
                    fs::create_dir_all(parent)?;
                }

                let codeword_matrix: Array2<i16> = extract_codeword_matrix(path)?;
                let mut file = std::fs::File::create(&out_path)?;
                codeword_matrix.write_npy(&mut file)?;
            }
        }
        Ok(())
    };

    // Process all selected files.
    process_files(&train_cover)?;
    process_files(&train_stego)?;
    process_files(&test_cover)?;
    process_files(&test_stego)?;

    Ok(())
}

pub fn extract_codeword_matrix(path: &Path) -> Result<Array2<i16>, Box<dyn std::error::Error>> {
    const FRAME_BYTES: usize = 10; // 80 bits
    const PRM_PER_FRAME: usize = 15;
    const MAX_FRAMES: usize = 100; // expect 100 frames for 1s files

    // Bit widths for each of the 15 parameters (sum == 80).
    // Order must match the dataset's frame parameter ordering.
    let bits: [usize; PRM_PER_FRAME] = [1, 7, 5, 5, 8, 1, 13, 4, 3, 3, 5, 13, 4, 4, 4];

    let mut f = File::open(path)?;
    let mut buf = [0u8; FRAME_BYTES];
    let mut rows: Vec<[i16; PRM_PER_FRAME]> = Vec::new();

    loop {
        // Try to read exactly 10 bytes for a frame
        match f.read_exact(&mut buf) {
            Ok(()) => {
                // Pack to u128 big-endian: buf[0] is most-significant byte
                let mut bits_buf: u128 = 0;
                for &b in &buf {
                    bits_buf = (bits_buf << 8) | (b as u128);
                }

                // Extract fields
                let mut offset = FRAME_BYTES * 8; // 80
                let mut row = [0i16; PRM_PER_FRAME];

                for (i, &n) in bits.iter().enumerate() {
                    // move offset left by n bits to point at current field start
                    offset -= n;
                    let mask: u128 = if n == 128 { u128::MAX } else { (1u128 << n) - 1u128 };
                    let val = ((bits_buf >> offset) & mask) as i16; // fits in i16
                    row[i] = val;
                }

                rows.push(row);
                if rows.len() >= MAX_FRAMES {
                    break;
                }
            }
            Err(e) => {
                // If EOF encountered normally, stop loop; otherwise return error.
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    break;
                } else {
                    return Err(Box::new(e));
                }
            }
        }
    }

    let frames = rows.len();
    if frames == 0 {
        // return an empty 0x15 array to avoid downstream panics; caller can handle it
        return Ok(Array2::<i16>::zeros((0, PRM_PER_FRAME)));
    }

    // Build ndarray from rows
    let mut arr = Array2::<i16>::zeros((frames, PRM_PER_FRAME));
    for (r, row) in rows.into_iter().enumerate() {
        for c in 0..PRM_PER_FRAME {
            arr[[r, c]] = row[c];
        }
    }

    Ok(arr)
}