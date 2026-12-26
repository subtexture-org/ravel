//! Move a store that was written under other addresses to the soul's own.
//!
//! A soul's addresses start with its root,
//! `https://subtexture.org/{squad}/{user}/ravel/…` ([`crate::names`]). A store
//! can hold others in two ways:
//!
//! - the bare addresses every store once used, `https://subtexture.org/ravel/…`;
//!   only addresses under `ravel/` move, since the bare root is shared;
//! - the soul's earlier root, after the soul changed squad or username; every
//!   address under that root moves, its soul and owner addresses included,
//!   since they name the same soul.
//!
//! The move builds a second store beside the first, copies every statement
//! across with its addresses changed, describes each graph, checks the two
//! agree, and only then puts the new one in place. The old store is kept,
//! renamed, and never removed here: removing a database is the machine
//! owner's call.
//!
//! Only addresses change. Text is never touched, so a turn that quotes an
//! old address still quotes it. The old memory and recent-turns graphs are
//! not copied, nor their descriptions: both are rebuilt under the new names,
//! from the soul's memory logs and its transcripts.

use crate::graph::{self, GraphKind};
use crate::names::{Names, BARE_ROOT, MEMORY_GRAPH, OLD_MEMORY_GRAPH, RECENT_GRAPH};
use anyhow::{bail, Context, Result};
use oxigraph::model::{GraphName, NamedNode, NamedOrBlankNode, Quad, Term, Triple};
use oxigraph::store::Store;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Beside the store while it is being built; a leftover one is from a run
/// that was stopped, and is rebuilt from nothing.
const BUILDING: &str = "oxigraph.readdressing";
/// What the old store is renamed to after a move off the bare addresses.
pub const KEPT: &str = "oxigraph.before-0.10-addresses";

/// What the old store is renamed to after a move off an earlier root:
/// `oxigraph.before-{squad}-{user}` of that root.
fn kept_name(old_base: &str) -> String {
    let root = old_base
        .strip_prefix(BARE_ROOT)
        .and_then(|r| r.strip_suffix("ravel/"))
        .unwrap_or("");
    if root.is_empty() {
        KEPT.to_string()
    } else {
        format!(
            "oxigraph.before-{}",
            root.trim_end_matches('/').replace('/', "-")
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Moved {
    /// Statements copied, addresses changed.
    pub copied: usize,
    /// Statements of the old memory and recent-turns graphs and their
    /// descriptions, left out and rebuilt.
    pub memory_left_out: usize,
    /// Transcript graphs, each now described.
    pub graphs: usize,
    /// Distinct turns, the same before and after or the move is refused.
    pub turns: usize,
    /// Where the old store is now.
    pub kept: PathBuf,
}

fn sibling(store_dir: &Path, name: &str) -> PathBuf {
    store_dir.with_file_name(name)
}

/// Every `…/ravel/` base a named graph of the store sits under that is not
/// this soul's own.
pub fn old_bases(store: &Store, names: &Names) -> Result<BTreeSet<String>> {
    let own = names.base();
    let mut out = BTreeSet::new();
    for g in store.named_graphs() {
        if let NamedOrBlankNode::NamedNode(n) = g? {
            let n = n.as_str();
            if n.starts_with(&own) || !n.starts_with(BARE_ROOT) {
                continue;
            }
            if let Some(i) = n.find("ravel/NamedGraph/") {
                out.insert(n[..i + "ravel/".len()].to_string());
            }
        }
    }
    Ok(out)
}

/// True when the store holds graphs under addresses that are not this
/// soul's. A repo with no squad and username keeps the bare ones.
pub fn is_old(store: &Store, names: &Names) -> Result<bool> {
    if names == &Names::bare() {
        return Ok(false);
    }
    Ok(!old_bases(store, names)?.is_empty())
}

/// Open a soul's store read-write, moving it to the soul's addresses first
/// if it is still under the old ones. Every writer opens through here.
pub fn open_current(repo: &Path, names: &Names) -> Result<Store> {
    open_current_in(repo, names, graph::keeps_stores_open())
}

/// [`open_current`], told whether store handles are shared in this process.
fn open_current_in(repo: &Path, names: &Names, shared: bool) -> Result<Store> {
    let store_dir = repo.join(crate::sync::STORE_SUBDIR);
    let store = graph::open(&store_dir)?;
    // A store found current under these names stays current: nothing writes
    // old addresses. Checked once per store and root per process, not on every
    // open; keyed by the root too, so a soul whose squad or username changes
    // while raveld runs is checked again and refused below, before any turn is
    // written under the new root.
    type Seen = std::collections::HashSet<(PathBuf, String)>;
    static CURRENT: std::sync::OnceLock<std::sync::Mutex<Seen>> = std::sync::OnceLock::new();
    let current = CURRENT.get_or_init(Default::default);
    let key = (store_dir.clone(), names.base());
    if current.lock().is_ok_and(|s| s.contains(&key)) {
        return Ok(store);
    }
    if !is_old(&store, names)? {
        if let Ok(mut s) = current.lock() {
            s.insert(key);
        }
        return Ok(store);
    }
    // A shared handle may be open in another thread, and RocksDB writes and
    // removes files by folder name: moving the folder under it would leave
    // the moved store missing files. raveld moves stores at start instead,
    // before it shares any handle ([`move_if_old`]). A `ravel` command run
    // beside a live raveld never gets this far: its read-write `graph::open`
    // above fails on the store's RocksDB LOCK, which raveld holds.
    if shared {
        bail!(
            "{}: the store is under other addresses and must move to {}; raveld moves a store \
             only as it starts, so restart raveld",
            repo.display(),
            names.base()
        );
    }
    drop(store);
    graph::release(&store_dir);
    eprintln!(
        "[raveld] {}: moving the store to {}",
        repo.display(),
        names.base()
    );
    let moved = move_store(&store_dir, names)?;
    eprintln!(
        "[raveld] {}: moved {} statements in {} graphs, {} turns; the old store is kept at {}",
        repo.display(),
        moved.copied,
        moved.graphs,
        moved.turns,
        moved.kept.display()
    );
    graph::release(&store_dir);
    let store = graph::open(&store_dir)?;
    crate::memory_log::project_into(&store, repo, names)?;
    Ok(store)
}

/// Move the store of the soul at `repo` if it is under other addresses, in
/// a process that has not yet started sharing store handles. A soul with no
/// store yet has nothing to move.
pub fn move_if_old(repo: &Path) -> Result<()> {
    if !repo
        .join(crate::sync::STORE_SUBDIR)
        .join("CURRENT")
        .exists()
    {
        return Ok(());
    }
    let names = Names::for_soul(repo)?;
    drop(open_current(repo, &names)?);
    graph::release(&repo.join(crate::sync::STORE_SUBDIR));
    Ok(())
}

fn turns(store: &Store) -> Result<usize> {
    let rows = graph::query_rows(
        store,
        "SELECT (COUNT(DISTINCT ?t) AS ?n) WHERE { GRAPH ?g { ?t a <https://subtexture.org/ontology/ravel/Turn> } }",
    )?;
    rows.first()
        .and_then(|r| r.get("n"))
        .and_then(|n| n.parse().ok())
        .context("counting turns")
}

/// The move itself. `store_dir` must not be open anywhere in this process.
pub fn move_store(store_dir: &Path, names: &Names) -> Result<Moved> {
    if names == &Names::bare() {
        bail!(
            "{} has no squad and username; its addresses do not move",
            store_dir.display()
        );
    }
    let old = graph::open_read_only(store_dir)?;
    let bases = old_bases(&old, names)?;
    let old_base = match bases.len() {
        0 => bail!(
            "{}: every graph is already under {}",
            store_dir.display(),
            names.base()
        ),
        1 => bases.into_iter().next().unwrap_or_default(),
        _ => bail!(
            "{}: graphs sit under more than one other address ({}); ravel moves one at a time \
             and will not guess which came first",
            store_dir.display(),
            bases.into_iter().collect::<Vec<_>>().join(", ")
        ),
    };
    let bare = old_base == Names::bare().base();
    // From the bare addresses only `ravel/` moves; from an earlier root, the
    // whole root does.
    let (from, to) = if bare {
        (old_base.clone(), names.base())
    } else {
        (
            old_base.trim_end_matches("ravel/").to_string(),
            names.root().to_string(),
        )
    };
    let building = sibling(store_dir, BUILDING);
    let kept = sibling(store_dir, &kept_name(&old_base));
    if kept.exists() {
        bail!(
            "{} already exists: an earlier move kept the old store there, and this one will not \
             write over it",
            kept.display()
        );
    }
    if building.exists() {
        std::fs::remove_dir_all(&building)
            .with_context(|| format!("clear the half-built {}", building.display()))?;
    }

    // The soul's own address ends in its username, so a renamed soul's is
    // mapped whole: `{old root}soul/Soul/{old name}` to the new one.
    let old_soul = (!bare).then(|| {
        let old_name = from.trim_end_matches('/').rsplit('/').next().unwrap_or("");
        format!("{from}soul/Soul/{old_name}")
    });
    let new_soul = names.owner();
    let iri = |n: NamedNode| -> NamedNode {
        if let (Some(o), Some(new)) = (&old_soul, &new_soul) {
            if n.as_str() == o {
                return NamedNode::new_unchecked(new.clone());
            }
        }
        match n.as_str().strip_prefix(&from) {
            Some(rest) => NamedNode::new_unchecked(format!("{to}{rest}")),
            None => n,
        }
    };
    fn subject(s: NamedOrBlankNode, iri: &dyn Fn(NamedNode) -> NamedNode) -> NamedOrBlankNode {
        match s {
            NamedOrBlankNode::NamedNode(n) => NamedOrBlankNode::NamedNode(iri(n)),
            b => b,
        }
    }
    fn term(t: Term, iri: &dyn Fn(NamedNode) -> NamedNode) -> Term {
        match t {
            Term::NamedNode(n) => Term::NamedNode(iri(n)),
            Term::Triple(t) => {
                let t = *t;
                Term::Triple(Box::new(Triple::new(
                    subject(t.subject, iri),
                    iri(t.predicate),
                    term(t.object, iri),
                )))
            }
            other => other,
        }
    }

    let rebuilt: Vec<String> = [OLD_MEMORY_GRAPH, MEMORY_GRAPH, RECENT_GRAPH]
        .iter()
        .map(|g| format!("{old_base}NamedGraph/{g}"))
        .collect();
    let left_out = |q: &Quad| -> bool {
        let in_rebuilt = matches!(&q.graph_name, GraphName::NamedNode(g) if rebuilt.iter().any(|r| r == g.as_str()));
        let describes_rebuilt = q.graph_name == GraphName::DefaultGraph
            && matches!(&q.subject, NamedOrBlankNode::NamedNode(n) if rebuilt.iter().any(|r| r == n.as_str()));
        in_rebuilt || describes_rebuilt
    };
    let turns_before = turns(&old)?;

    let new = graph::open(&building)?;
    let mut copied = 0usize;
    let mut memory_left_out = 0usize;
    let mut graphs: BTreeSet<String> = BTreeSet::new();
    {
        let mut loader = new.bulk_loader();
        let moved = old.iter().filter_map(|q| {
            let q = match q {
                Ok(q) => q,
                Err(e) => return Some(Err(anyhow::Error::from(e))),
            };
            if left_out(&q) {
                memory_left_out += 1;
                return None;
            }
            let graph_name = match q.graph_name {
                GraphName::NamedNode(g) => {
                    let g = iri(g);
                    if !graphs.contains(g.as_str()) {
                        graphs.insert(g.as_str().to_string());
                    }
                    GraphName::NamedNode(g)
                }
                other => other,
            };
            copied += 1;
            Some(Ok(Quad::new(
                subject(q.subject, &iri),
                iri(q.predicate),
                term(q.object, &iri),
                graph_name,
            )))
        });
        loader.load_ok_quads::<anyhow::Error, anyhow::Error>(moved)?;
        loader.commit()?;
    }
    // Graphs under the bare addresses were never described. Those under an
    // earlier root were, and their descriptions moved with them.
    if bare {
        for g in &graphs {
            let g = NamedNode::new(g)?;
            graph::describe_graph(&new, names, &g, GraphKind::Transcript)?;
        }
    }
    new.flush()?;

    // Nothing is put in place unless the two stores agree.
    let turns_after = turns(&new)?;
    let total = old.len()?;
    if turns_after != turns_before || copied + memory_left_out != total {
        drop(new);
        let _ = std::fs::remove_dir_all(&building);
        bail!(
            "{}: the moved store does not match and was thrown away. Turns {turns_before} before, \
             {turns_after} after; {total} statements before, {copied} copied and \
             {memory_left_out} memory statements left out. The old store is untouched",
            store_dir.display()
        );
    }
    drop(new);
    drop(old);
    std::fs::rename(store_dir, &kept)
        .with_context(|| format!("set the old store aside at {}", kept.display()))?;
    if let Err(e) = std::fs::rename(&building, store_dir) {
        // Put the old one back, so the soul is never left with no store.
        let _ = std::fs::rename(&kept, store_dir);
        return Err(e).with_context(|| format!("put the moved store at {}", store_dir.display()));
    }
    Ok(Moved {
        copied,
        memory_left_out,
        graphs: graphs.len(),
        turns: turns_after,
        kept,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxigraph::io::RdfFormat;

    const OLD: &str = r#"
<https://subtexture.org/ravel/Turn/t1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://subtexture.org/ontology/ravel/Turn> <https://subtexture.org/ravel/NamedGraph/a> .
<https://subtexture.org/ravel/Turn/t1> <https://subtexture.org/ontology/ravel/text> "see <https://subtexture.org/ravel/Turn/t0>" <https://subtexture.org/ravel/NamedGraph/a> .
<https://subtexture.org/ravel/Turn/t2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://subtexture.org/ontology/ravel/Turn> <https://subtexture.org/ravel/NamedGraph/b> .
<https://subtexture.org/ravel/Claim/c1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#reifies> <<( <https://subtexture.org/ravel/Turn/t2> <https://subtexture.org/ontology/ravel/replyTo> <https://subtexture.org/ravel/Turn/t1> )>> <https://subtexture.org/ravel/NamedGraph/b> .
<https://subtexture.org/ravel/Turn/t2> <https://subtexture.org/ontology/ravel/claimedSenderSoul> <https://subtexture.org/7r1pl3f0rc3/m4xx/soul/Soul/m4xx> <https://subtexture.org/ravel/NamedGraph/b> .
<https://subtexture.org/ravel/Memory/0-1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://subtexture.org/ontology/ravel/Memory> <https://subtexture.org/ravel/NamedGraph/memory-v1> .
"#;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("ravel-readdress-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_store_moves_whole_and_the_old_one_is_kept() {
        let dir = scratch("move");
        let store_dir = dir.join("oxigraph");
        {
            let s = graph::open(&store_dir).unwrap();
            s.load_from_reader(RdfFormat::NQuads, OLD.as_bytes())
                .unwrap();
            s.flush().unwrap();
        }
        let names = Names::new("7r1pl3f0rc3", "spacegoat").unwrap();
        let moved = move_store(&store_dir, &names).unwrap();
        assert_eq!(moved.copied, 5);
        assert_eq!(moved.memory_left_out, 1);
        assert_eq!(moved.graphs, 2);
        assert_eq!(moved.turns, 2);
        assert!(moved.kept.join("CURRENT").exists(), "the old store is kept");

        let s = graph::open(&store_dir).unwrap();
        assert!(!is_old(&s, &names).unwrap());
        let root = "https://subtexture.org/7r1pl3f0rc3/spacegoat/ravel/";
        let ask = |q: &str| graph::query_rows(&s, q).unwrap();
        // No address is left under the old base, as subject, object, graph,
        // or inside a triple term.
        let dump: Vec<String> = s.iter().map(|q| q.unwrap().to_string()).collect();
        for line in &dump {
            let without_text = line.replace("\"see <https://subtexture.org/ravel/Turn/t0>\"", "");
            assert!(
                !without_text.contains("<https://subtexture.org/ravel/"),
                "old address left in: {line}"
            );
        }
        // Text is not an address: the quoted one is exactly as it was.
        assert!(dump
            .iter()
            .any(|l| l.contains("\"see <https://subtexture.org/ravel/Turn/t0>\"")));
        // Another soul's address is not ravel's to move.
        assert!(dump
            .iter()
            .any(|l| l.contains("<https://subtexture.org/7r1pl3f0rc3/m4xx/soul/Soul/m4xx>")));
        // The triple term moved with everything else.
        assert!(dump
            .iter()
            .any(|l| l.contains(&format!("<<( <{root}Turn/t2>"))));
        // Each transcript graph is described in the unnamed graph.
        let described = ask(
            "SELECT ?g ?o WHERE { ?g a <https://subtexture.org/ontology/ravel/TranscriptGraph> ; \
             <https://subtexture.org/ontology/ravel/owner> ?o ; \
             <https://subtexture.org/ontology/ravel/visibility> \"private\" } ORDER BY ?g",
        );
        assert_eq!(described.len(), 2);
        assert_eq!(described[0]["g"], format!("{root}NamedGraph/a"));
        assert_eq!(
            described[0]["o"],
            "https://subtexture.org/7r1pl3f0rc3/spacegoat/soul/Soul/spacegoat"
        );
        drop(s);

        // A second move has nothing to do and will not write over the kept store.
        assert!(move_store(&store_dir, &names).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Every statement, in any graph, that names an address under a soul
    /// root other than `own`: the subject, the graph, or an object.
    fn other_roots(own: &str) -> String {
        format!(
            "{{ GRAPH ?g {{ ?s ?p ?o }} }} UNION {{ ?s ?p ?o }} FILTER((REGEX(STR(?s), \"^https://subtexture.org/[^/]+/[^/]+/ravel/\") && !STRSTARTS(STR(?s), \"{own}\")) || (BOUND(?g) && !STRSTARTS(STR(?g), \"{own}\")) || (isIRI(?o) && REGEX(STR(?o), \"^https://subtexture.org/[^/]+/[^/]+/(ravel|soul)/\") && !STRSTARTS(STR(?o), \"https://subtexture.org/ontology/\") && !STRSTARTS(STR(?o), \"{own}\")))"
        )
    }

    /// The move on a copy of a real soul's `.lex/repo.yml` and `.ravel/`,
    /// never on the soul itself:
    /// `RAVEL_TRIAL_REPO=<copy> cargo test --release real_store_move -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_store_move() {
        let repo = PathBuf::from(std::env::var("RAVEL_TRIAL_REPO").expect("RAVEL_TRIAL_REPO"));
        let names = Names::for_soul(&repo).unwrap();
        let store_dir = repo.join(crate::sync::STORE_SUBDIR);
        let counts = |s: &Store, label: &str| {
            let one = |q: &str| {
                graph::query_rows(s, q).unwrap()[0]
                    .values()
                    .next()
                    .cloned()
                    .unwrap_or_default()
            };
            let r = "https://subtexture.org/ontology/ravel/";
            println!("{label}");
            println!("  statements        {}", s.len().unwrap());
            println!(
                "  named graphs      {}",
                one("SELECT (COUNT(DISTINCT ?g) AS ?n) WHERE { GRAPH ?g { ?s ?p ?o } }")
            );
            println!(
                "  turns             {}",
                one(&format!(
                    "SELECT (COUNT(DISTINCT ?t) AS ?n) WHERE {{ GRAPH ?g {{ ?t a <{r}Turn> }} }}"
                ))
            );
            println!(
                "  turn rows         {}",
                one(&format!(
                    "SELECT (COUNT(?t) AS ?n) WHERE {{ GRAPH ?g {{ ?t a <{r}Turn> }} }}"
                ))
            );
            println!(
                "  memory notes      {}",
                one(&format!(
                    "SELECT (COUNT(?m) AS ?n) WHERE {{ GRAPH ?g {{ ?m <{r}memoryLevel> 0 }} }}"
                ))
            );
            println!("  memory merges     {}", one(&format!("SELECT (COUNT(?m) AS ?n) WHERE {{ GRAPH ?g {{ ?m <{r}memoryLevel> ?l FILTER(?l > 0) }} }}")));
            println!("  note-to-turn links that land on a turn  {}", one(&format!("SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH ?mg {{ ?m <{r}memoryLevel> 0 ; <{r}relatedToId> ?t }} FILTER EXISTS {{ GRAPH ?g {{ ?t a <{r}Turn> }} }} }}")));
            println!(
                "  graphs described  {}",
                one(&format!(
                    "SELECT (COUNT(DISTINCT ?g) AS ?n) WHERE {{ ?g <{r}visibility> ?v }}"
                ))
            );
            println!("  old addresses     {}", one("SELECT (COUNT(*) AS ?n) WHERE { GRAPH ?g { ?s ?p ?o } FILTER(STRSTARTS(STR(?s), \"https://subtexture.org/ravel/\")) }"));
            println!(
                "  other roots       {}",
                one(&format!(
                    "SELECT (COUNT(*) AS ?n) WHERE {{ {} }}",
                    other_roots(names.root())
                ))
            );
        };
        {
            let s = graph::open_read_only(&store_dir).unwrap();
            counts(&s, "BEFORE");
        }
        let t = std::time::Instant::now();
        let s = open_current(&repo, &names).unwrap();
        println!(
            "moved and memory rebuilt in {:.1}s",
            t.elapsed().as_secs_f64()
        );
        counts(&s, "AFTER");
        let own = names.root();
        for r in graph::query_rows(
            &s,
            &format!(
                "SELECT ?s ?p ?o ?g WHERE {{ {} }} LIMIT 6",
                other_roots(own)
            ),
        )
        .unwrap()
        {
            println!("  left: {r:?}");
        }
        // What an outside caller sees: base names, and a short address read
        // against this soul's root.
        let p = "PREFIX subtexture: <https://subtexture.org/ontology/subtexture/> PREFIX ravel: <https://subtexture.org/ontology/ravel/>";
        for (label, q) in [
            ("?g a subtexture:NamedGraph", format!("{p} SELECT (COUNT(DISTINCT ?g) AS ?n) WHERE {{ ?g a subtexture:NamedGraph }}")),
            ("?g a subtexture:DefaultGraph", format!("{p} SELECT (COUNT(DISTINCT ?g) AS ?n) WHERE {{ ?g a subtexture:DefaultGraph }}")),
            ("?g subtexture:owner ?o", format!("{p} SELECT (COUNT(DISTINCT ?g) AS ?n) WHERE {{ ?g subtexture:owner ?o }}")),
            ("memory in GRAPH <ravel/NamedGraph/optmem>", format!("{p} SELECT (COUNT(?m) AS ?n) WHERE {{ GRAPH <ravel/NamedGraph/optmem> {{ ?m a ravel:Memory }} }}")),
            ("turns, no GRAPH", format!("{p} SELECT (COUNT(?t) AS ?n) WHERE {{ ?t a ravel:Turn }}")),
        ] {
            let t = std::time::Instant::now();
            let (r, _) = crate::outside::run(&s, &q, names.root()).unwrap();
            let oxigraph::sparql::QueryResults::Solutions(sols) = r else { panic!() };
            let rows: Vec<_> = sols.map(|r| r.unwrap()).collect();
            println!("  outside: {label} = {}  ({:.2}s)", rows[0].iter().map(|(_, v)| v.to_string()).collect::<String>(), t.elapsed().as_secs_f64());
        }
    }

    const RENAMED: &str = r#"
<https://subtexture.org/oldsquad/oldname/ravel/Turn/t1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://subtexture.org/ontology/ravel/Turn> <https://subtexture.org/oldsquad/oldname/ravel/NamedGraph/a> .
<https://subtexture.org/oldsquad/oldname/ravel/Turn/t1> <https://subtexture.org/ontology/ravel/text> "see <https://subtexture.org/oldsquad/oldname/ravel/Turn/t0>" <https://subtexture.org/oldsquad/oldname/ravel/NamedGraph/a> .
<https://subtexture.org/oldsquad/oldname/ravel/Turn/t1> <https://subtexture.org/ontology/ravel/claimedSenderSoul> <https://subtexture.org/oldsquad/peer/soul/Soul/peer> <https://subtexture.org/oldsquad/oldname/ravel/NamedGraph/a> .
<https://subtexture.org/oldsquad/oldname/ravel/NamedGraph/a> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://subtexture.org/ontology/ravel/TranscriptGraph> .
<https://subtexture.org/oldsquad/oldname/ravel/NamedGraph/a> <https://subtexture.org/ontology/ravel/owner> <https://subtexture.org/oldsquad/oldname/soul/Soul/oldname> .
<https://subtexture.org/oldsquad/oldname/ravel/Memory/0-1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://subtexture.org/ontology/ravel/Memory> <https://subtexture.org/oldsquad/oldname/ravel/NamedGraph/optmem> .
<https://subtexture.org/oldsquad/oldname/ravel/NamedGraph/optmem> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://subtexture.org/ontology/ravel/MemoryGraph> .
<https://subtexture.org/oldsquad/oldname/ravel/Turn/t1> <https://subtexture.org/ontology/ravel/listed> "1" <https://subtexture.org/oldsquad/oldname/ravel/NamedGraph/recent> .
<https://subtexture.org/newsquad/newname/ravel/Turn/t2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://subtexture.org/ontology/ravel/Turn> <https://subtexture.org/newsquad/newname/ravel/NamedGraph/b> .
"#;

    #[test]
    fn a_renamed_soul_moves_off_its_earlier_root() {
        let dir = scratch("renamed");
        let store_dir = dir.join("oxigraph");
        {
            let s = graph::open(&store_dir).unwrap();
            s.load_from_reader(RdfFormat::NQuads, RENAMED.as_bytes())
                .unwrap();
            s.flush().unwrap();
        }
        let names = Names::new("newsquad", "newname").unwrap();
        {
            let s = graph::open_read_only(&store_dir).unwrap();
            assert!(is_old(&s, &names).unwrap());
            assert_eq!(
                old_bases(&s, &names)
                    .unwrap()
                    .into_iter()
                    .collect::<Vec<_>>(),
                vec!["https://subtexture.org/oldsquad/oldname/ravel/".to_string()]
            );
        }
        let moved = move_store(&store_dir, &names).unwrap();
        assert_eq!(moved.turns, 2);
        // The old memory graph, its description and the old recent list.
        assert_eq!(moved.memory_left_out, 3);
        assert_eq!(moved.copied, 6);
        assert!(moved.kept.ends_with("oxigraph.before-oldsquad-oldname"));
        assert!(moved.kept.join("CURRENT").exists(), "the old store is kept");

        let s = graph::open(&store_dir).unwrap();
        assert!(!is_old(&s, &names).unwrap());
        let dump: Vec<String> = s.iter().map(|q| q.unwrap().to_string()).collect();
        let text = "\"see <https://subtexture.org/oldsquad/oldname/ravel/Turn/t0>\"";
        for line in &dump {
            assert!(
                !line.replace(text, "").contains("/oldsquad/oldname/"),
                "old address left in: {line}"
            );
        }
        // Text keeps its words; another soul's address stays its own.
        assert!(dump.iter().any(|l| l.contains(text)));
        assert!(dump
            .iter()
            .any(|l| l.contains("<https://subtexture.org/oldsquad/peer/soul/Soul/peer>")));
        // The description moved, its owner with it.
        assert!(dump.iter().any(|l| l.contains(
            "<https://subtexture.org/newsquad/newname/ravel/NamedGraph/a> <https://subtexture.org/ontology/ravel/owner> <https://subtexture.org/newsquad/newname/soul/Soul/newname>"
        )));
        // The graph already under the new root is untouched.
        assert!(dump
            .iter()
            .any(|l| l.contains("<https://subtexture.org/newsquad/newname/ravel/NamedGraph/b>")));
        assert!(!dump.iter().any(|l| l.contains("NamedGraph/optmem")));
        assert!(!dump.iter().any(|l| l.contains("NamedGraph/recent")));
        drop(s);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_store_is_never_moved_under_a_shared_handle() {
        let dir = scratch("live");
        let repo = dir.join("soul");
        let store_dir = repo.join(crate::sync::STORE_SUBDIR);
        std::fs::create_dir_all(repo.join(".lex")).unwrap();
        std::fs::create_dir_all(store_dir.parent().unwrap()).unwrap();
        std::fs::write(
            repo.join(".lex/repo.yml"),
            "squad: newsquad\nusername: newname\n",
        )
        .unwrap();
        {
            let s = graph::open(&store_dir).unwrap();
            s.load_from_reader(RdfFormat::NQuads, RENAMED.as_bytes())
                .unwrap();
            s.flush().unwrap();
        }
        let names = Names::for_soul(&repo).unwrap();
        let e = open_current_in(&repo, &names, true)
            .err()
            .expect("a live move must be refused");
        assert!(format!("{e}").contains("restart raveld"), "{e}");
        assert!(!sibling(&store_dir, "oxigraph.before-oldsquad-oldname").exists());
        // Unshared, the same store moves.
        drop(open_current_in(&repo, &names, false).unwrap());
        assert!(sibling(&store_dir, "oxigraph.before-oldsquad-oldname").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_soul_renamed_while_raveld_runs_is_checked_again() {
        let dir = scratch("renamed-live");
        let repo = dir.join("soul");
        let store_dir = repo.join(crate::sync::STORE_SUBDIR);
        std::fs::create_dir_all(repo.join(".lex")).unwrap();
        std::fs::create_dir_all(store_dir.parent().unwrap()).unwrap();
        let yml = repo.join(".lex/repo.yml");
        std::fs::write(&yml, "squad: oldsquad\nusername: oldname\n").unwrap();
        // Only the lines under the old root, so the store starts current.
        let old_only: String = RENAMED
            .lines()
            .filter(|l| !l.contains("/newsquad/newname/"))
            .map(|l| format!("{l}\n"))
            .collect();
        {
            let s = graph::open(&store_dir).unwrap();
            s.load_from_reader(RdfFormat::NQuads, old_only.as_bytes())
                .unwrap();
            s.flush().unwrap();
        }
        let before = Names::for_soul(&repo).unwrap();
        drop(open_current_in(&repo, &before, true).expect("current under its own names"));
        std::fs::write(&yml, "squad: newsquad\nusername: newname\n").unwrap();
        let after = Names::for_soul(&repo).unwrap();
        let e = open_current_in(&repo, &after, true)
            .err()
            .expect("a rename while running must reach the check");
        assert!(!sibling(&store_dir, "oxigraph.before-oldsquad-oldname").exists());
        assert!(format!("{e}").contains("restart raveld"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn two_other_roots_are_refused_not_guessed() {
        let dir = scratch("tworoots");
        let store_dir = dir.join("oxigraph");
        {
            let s = graph::open(&store_dir).unwrap();
            s.load_from_reader(
                RdfFormat::NQuads,
                format!(
                    "{RENAMED}<https://subtexture.org/x/y/ravel/Turn/t9> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://subtexture.org/ontology/ravel/Turn> <https://subtexture.org/x/y/ravel/NamedGraph/c> .\n"
                )
                .as_bytes(),
            )
            .unwrap();
            s.flush().unwrap();
        }
        let names = Names::new("newsquad", "newname").unwrap();
        let e = move_store(&store_dir, &names).unwrap_err();
        assert!(format!("{e}").contains("more than one"), "{e}");
        assert!(!dir.join("oxigraph.before-oldsquad-oldname").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_repo_with_no_squad_is_never_old() {
        let dir = scratch("bare");
        let s = graph::open(dir.join("oxigraph")).unwrap();
        s.load_from_reader(RdfFormat::NQuads, OLD.as_bytes())
            .unwrap();
        assert!(!is_old(&s, &Names::bare()).unwrap());
        assert!(is_old(&s, &Names::new("7r1pl3f0rc3", "spacegoat").unwrap()).unwrap());
        drop(s);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
