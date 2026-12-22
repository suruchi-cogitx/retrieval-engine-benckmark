//! Users and their API keys.
//!
//! Each user has a name and one key. Only the SHA-256 hash of each key is
//! stored, in `users.json` inside the data folder, and only the file's owner
//! may read it (permissions 0600). Keys are 32 random bytes, so a fast hash is
//! enough: unlike a password, a random key cannot be found from its hash by
//! trying likely values.
//!
//! The server reads the file once, at startup. The commands that change it
//! (`add-user`, `remove-user`) take effect when the server is restarted.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const USERS_FILE: &str = "users.json";
/// Makes keys easy to recognise, for example in a leaked log.
const KEY_PREFIX: &str = "rk_";
const KEY_BYTES: usize = 32;
/// Names become folder names, so they are kept short and plain.
pub const MAX_NAME_CHARS: usize = 64;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct User {
    pub name: String,
    pub key_sha256: String,
    pub created_unix_seconds: u64,
}

/// The contents of `users.json`.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct UsersFile {
    users: Vec<User>,
}

/// The users, as read at startup.
#[derive(Debug)]
pub struct Users {
    users: Vec<User>,
}

impl Users {
    /// Reads the users file in `data`. A missing file means there are no users.
    /// Refuses a file that other accounts on this computer can read or change.
    pub fn load(data: &Path) -> Result<Self> {
        let path = data.join(USERS_FILE);
        let Some(file) = read_file(&path)? else {
            return Ok(Self { users: Vec::new() });
        };
        Ok(Self { users: file.users })
    }

    /// The name of the user with this key, if any.
    ///
    /// Every stored hash is compared, each in full, so the time taken does not
    /// reveal which user or how much of a hash matched.
    pub fn find(&self, key: &str) -> Option<&str> {
        let hash = sha256_hex(key);
        let mut found = None;
        for user in &self.users {
            if same_bytes(hash.as_bytes(), user.key_sha256.as_bytes()) {
                found = Some(user.name.as_str());
            }
        }
        found
    }

    pub fn list(&self) -> &[User] {
        &self.users
    }

    pub fn is_empty(&self) -> bool {
        self.users.is_empty()
    }
}

/// Gives `name` a new key and returns it. This is the only time the key is
/// available. If the user exists, the old key stops working: this is how a key
/// is rotated. The second value says whether an existing user was changed.
pub fn add_user(data: &Path, name: &str) -> Result<(String, bool)> {
    check_name(name)?;
    let path = data.join(USERS_FILE);
    let mut file = read_file(&path)?.unwrap_or_default();

    let key = new_key()?;
    let user = User {
        name: name.into(),
        key_sha256: sha256_hex(&key),
        created_unix_seconds: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
    };
    let replaced = match file.users.iter_mut().find(|u| u.name == name) {
        Some(existing) => {
            *existing = user;
            true
        }
        None => {
            file.users.push(user);
            false
        }
    };
    write_file(data, &file)?;
    Ok((key, replaced))
}

/// Removes `name` and its key. Returns `false` if there was no such user.
/// The user's collections stay on disk.
pub fn remove_user(data: &Path, name: &str) -> Result<bool> {
    let path = data.join(USERS_FILE);
    let Some(mut file) = read_file(&path)? else {
        return Ok(false);
    };
    let before = file.users.len();
    file.users.retain(|u| u.name != name);
    if file.users.len() == before {
        return Ok(false);
    }
    write_file(data, &file)?;
    Ok(true)
}

/// A user or collection name: 1 to 64 characters, each a lowercase letter, a
/// digit, `-` or `_`. Names become folder names, so nothing else is allowed:
/// no `/`, no `..`, and no capitals, which some file systems treat as equal to
/// lowercase.
pub fn check_name(name: &str) -> Result<()> {
    let plain = name
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
    ensure!(
        !name.is_empty() && name.len() <= MAX_NAME_CHARS && plain,
        "{name:?} is not a valid name: use 1 to {MAX_NAME_CHARS} lowercase letters, digits, '-' or '_'"
    );
    Ok(())
}

/// Reads and checks the users file. `None` if it does not exist.
fn read_file(path: &Path) -> Result<Option<UsersFile>> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("cannot open {}", path.display())),
    };
    let mode = file
        .metadata()
        .with_context(|| format!("cannot check {}", path.display()))?
        .permissions()
        .mode();
    ensure!(
        mode & 0o077 == 0,
        "{} can be read or changed by other accounts on this computer (permissions {:o}); run: chmod 600 {}",
        path.display(),
        mode & 0o777,
        path.display()
    );
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .with_context(|| format!("cannot read {}", path.display()))?;
    let users: UsersFile =
        serde_json::from_slice(&bytes).with_context(|| format!("problem in {}", path.display()))?;

    for user in &users.users {
        check_name(&user.name).with_context(|| format!("problem in {}", path.display()))?;
    }
    let mut names: Vec<&str> = users.users.iter().map(|u| u.name.as_str()).collect();
    names.sort_unstable();
    names.dedup();
    ensure!(
        names.len() == users.users.len(),
        "{} lists a user twice",
        path.display()
    );
    Ok(Some(users))
}

/// Replaces the users file in one step: a temporary file is written and
/// flushed to disk, then renamed over the old one. A crash leaves either the
/// old file or the new one, never half of one.
fn write_file(data: &Path, users: &UsersFile) -> Result<()> {
    create_data_folder(data)?;
    let path = data.join(USERS_FILE);
    let temporary = data.join(format!("{USERS_FILE}.tmp"));
    let mut bytes = serde_json::to_vec_pretty(users)?;
    bytes.push(b'\n');

    // A leftover from a crash may have other permissions, so it is removed and
    // the file is created again with 0600.
    match fs::remove_file(&temporary) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(e).with_context(|| format!("cannot remove {}", temporary.display()));
        }
        _ => {}
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temporary)
        .with_context(|| format!("cannot create {}", temporary.display()))?;
    // The mode above is reduced by the umask; this makes it exact.
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    file.write_all(&bytes)?;
    file.sync_all()
        .with_context(|| format!("cannot write {}", temporary.display()))?;
    fs::rename(&temporary, &path)
        .with_context(|| format!("cannot replace {}", path.display()))?;
    // Makes the rename itself survive a power cut.
    File::open(data)
        .and_then(|folder| folder.sync_all())
        .with_context(|| format!("cannot flush {}", data.display()))?;
    Ok(())
}

/// Creates the data folder, readable only by its owner, if it does not exist.
pub fn create_data_folder(data: &Path) -> Result<()> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(data)
        .with_context(|| format!("cannot create {}", data.display()))
}

/// `rk_` followed by 32 random bytes in hex. The bytes come from the
/// operating system's random generator, so no extra library is needed.
fn new_key() -> Result<String> {
    let mut bytes = [0u8; KEY_BYTES];
    File::open("/dev/urandom")
        .and_then(|mut random| random.read_exact(&mut bytes))
        .context("cannot read random bytes from /dev/urandom")?;
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!("{KEY_PREFIX}{hex}"))
}

pub fn sha256_hex(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

/// Compares every byte, so the time taken does not reveal how much matched.
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |diff, (x, y)| diff | (x ^ y)) == 0
}

/// The path of the users file, for messages.
pub fn users_path(data: &Path) -> PathBuf {
    data.join(USERS_FILE)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh folder for one test, removed afterwards.
    struct TestFolder(PathBuf);

    impl TestFolder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "retrieval-server-users-{name}-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }
    }

    impl Drop for TestFolder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn missing_file_means_no_users() {
        let folder = TestFolder::new("missing");
        let users = Users::load(&folder.0).unwrap();
        assert!(users.is_empty());
        assert_eq!(users.find("rk_anything"), None);
    }

    #[test]
    fn added_user_is_found_by_key_only() {
        let folder = TestFolder::new("added");
        let (alice_key, replaced) = add_user(&folder.0, "alice").unwrap();
        assert!(!replaced);
        let (bob_key, _) = add_user(&folder.0, "bob").unwrap();

        let users = Users::load(&folder.0).unwrap();
        assert_eq!(users.find(&alice_key), Some("alice"));
        assert_eq!(users.find(&bob_key), Some("bob"));
        assert_eq!(users.find("rk_wrong"), None);
        assert_eq!(users.find(""), None);
        // The hash itself is not a key.
        assert_eq!(users.find(&sha256_hex(&alice_key)), None);
    }

    #[test]
    fn keys_are_random_and_never_stored() {
        let folder = TestFolder::new("stored");
        let (first, _) = add_user(&folder.0, "alice").unwrap();
        let (second, _) = add_user(&folder.0, "bob").unwrap();
        assert_ne!(first, second);
        assert!(first.starts_with(KEY_PREFIX));
        assert_eq!(first.len(), KEY_PREFIX.len() + 2 * KEY_BYTES);

        let contents = fs::read_to_string(users_path(&folder.0)).unwrap();
        assert!(!contents.contains(&first));
        assert!(!contents.contains(&second));
        assert!(contents.contains(&sha256_hex(&first)));
    }

    #[test]
    fn file_and_folder_are_private() {
        let folder = TestFolder::new("private");
        add_user(&folder.0, "alice").unwrap();
        assert_eq!(mode(&users_path(&folder.0)), 0o600);
        assert_eq!(mode(&folder.0), 0o700);
    }

    #[test]
    fn adding_again_rotates_the_key() {
        let folder = TestFolder::new("rotate");
        let (old, _) = add_user(&folder.0, "alice").unwrap();
        let (new, replaced) = add_user(&folder.0, "alice").unwrap();
        assert!(replaced);

        let users = Users::load(&folder.0).unwrap();
        assert_eq!(users.list().len(), 1);
        assert_eq!(users.find(&old), None);
        assert_eq!(users.find(&new), Some("alice"));
    }

    #[test]
    fn removed_user_loses_access() {
        let folder = TestFolder::new("remove");
        let (alice, _) = add_user(&folder.0, "alice").unwrap();
        let (bob, _) = add_user(&folder.0, "bob").unwrap();
        assert!(remove_user(&folder.0, "alice").unwrap());
        assert!(!remove_user(&folder.0, "alice").unwrap());
        assert!(!remove_user(&folder.0, "nobody").unwrap());

        let users = Users::load(&folder.0).unwrap();
        assert_eq!(users.find(&alice), None);
        assert_eq!(users.find(&bob), Some("bob"));
    }

    #[test]
    fn readable_file_is_refused() {
        let folder = TestFolder::new("readable");
        add_user(&folder.0, "alice").unwrap();
        let path = users_path(&folder.0);
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();

        let error = Users::load(&folder.0).unwrap_err().to_string();
        assert!(error.contains("chmod 600"), "{error}");
        // Changing it is refused too, so a bad file is never silently rewritten.
        assert!(add_user(&folder.0, "bob").is_err());
    }

    #[test]
    fn duplicate_users_in_the_file_are_refused() {
        let folder = TestFolder::new("duplicate");
        add_user(&folder.0, "alice").unwrap();
        let path = users_path(&folder.0);
        let mut file: UsersFile = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        file.users.push(file.users[0].clone());
        write_file(&folder.0, &file).unwrap();
        assert!(Users::load(&folder.0).is_err());
    }

    #[test]
    fn names_are_checked() {
        for good in ["alice", "team-2", "a_b", &"a".repeat(MAX_NAME_CHARS)] {
            assert!(check_name(good).is_ok(), "{good}");
        }
        let too_long = "a".repeat(MAX_NAME_CHARS + 1);
        for bad in ["", "Alice", "a/b", "..", ".", "a b", "é", "a\n", too_long.as_str()] {
            assert!(check_name(bad).is_err(), "{bad:?}");
        }
        let folder = TestFolder::new("names");
        assert!(add_user(&folder.0, "../escape").is_err());
        assert!(!users_path(&folder.0).exists());
    }
}
