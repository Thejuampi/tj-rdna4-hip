-------------------------- MODULE EngineBatchKV --------------------------
EXTENDS Naturals, Integers, Sequences, FiniteSets, TLC
CONSTANT Bug
VARIABLES mode, x
vars == <<mode,x>>
S == {0,1}
Pages == 1..4
Both(v) == [i \in S |-> v]
Base(i) == 4088 + i*8
Min(a,b) == IF a < b THEN a ELSE b
Max(a,b) == IF a > b THEN a ELSE b
\* Independent bounded projections avoid multiplying unrelated environmental
\* choices. A stream fence, a 256-row chunk and a target walk are atomic.
\* GPU and disk calls eventually return or fault. Each turn has finite work.
\* One map entry is one complete 256-token full-KV page. Refcounts are
\* updated by the allocator, independently checked against both ordered maps.
N == Cardinality(Pages)
Range(m) == {m[j] : j \in DOMAIN m}
Owners(p) == {i \in S : p \in Range(x.map[i])}
Writable(i, targets) ==
  \A p \in targets : x.ref[p] = 1 /\ Owners(p) = {i}
PageInit == [map |-> Both(<<>>), free |-> Pages, reserved |-> Both(0),
             shared |-> Both(0), ref |-> [p \in Pages |-> 0], pins |-> {},
             pinned |-> Both({}), badWrite |-> FALSE, denied |-> <<>>]
PoolInit == PageInit @@
            [phase |-> Both("idle"), ticket |-> Both(0), next |-> 1,
             graph |-> Both(0), epoch |-> Both(0), tags |-> [p \in Pages |-> 0],
             origin |-> Both(<<>>)]
CommitInit == [phase |-> Both("prefill"), pos |-> [i \in S |-> Base(i)-512],
               accepted |-> Both(0), rng |-> Both(0), drawn |-> Both(0),
               feature |-> Both(-1), published |-> Both(0), tag |-> Both(<<>>),
               inputs |-> Both(0), cancelled |-> {}, high |-> Both(0)]
DraftCapacity == IF Bug="smallDraftRing" THEN 2064 ELSE 2304
DraftSlack == DraftCapacity - 2048
RingInit == [phase |-> "ready", pos |-> 4088, width |-> 0, rows |-> 0,
             te |-> 4088, de |-> 4088, tf |-> 4088-2304, df |-> 4088-DraftCapacity,
             saved |-> 3840, draft |-> TRUE]
SwitchInit == [queue |-> <<1,2,3,4>>, leases |-> {}, done |-> {},
               epoch |-> 1, barrier |-> FALSE, bypass |-> FALSE]
hardCap == 107374182
Committed == [pos |-> 512, checkpoint |-> 512, anchor |-> 256, map |-> <<2,1,3>>]
\* Owner at a client stop. The peer may share the first immutable page.
\* The pending output and the speculative tail are outside committed IDs.
PeerMap(kind) == CASE kind="solo" -> <<>> [] kind="cow" -> <<2,4>> [] OTHER -> <<4>>
ClientInit(i,kind,at) ==
  LET peer == PeerMap(kind)
      m == i :> Committed.map @@ (1-i) :> peer
      p == IF at="prefill" THEN 768 ELSE 513
  IN [PageInit EXCEPT !.map=m, !.reserved=[j \in S |-> Len(m[j])],
        !.shared=Both(IF kind="cow" THEN 1 ELSE 0),
        !.free=Pages \ (Range(m[0]) \cup Range(m[1])),
        !.ref=[q \in Pages |-> Cardinality({j \in S : q \in Range(m[j])})]] @@
     [lane |-> i, kind |-> kind, at |-> at,
      phase |-> "cancel", committed |-> p, pos |-> p, checkpoint |-> 512,
      anchor |-> 256, high |-> IF at="prefill" THEN p ELSE p+15,
      archive |-> 0, cached |-> 0, fault |-> FALSE]
PressureInit == Committed @@
  [phase |-> "admit", budget |-> 6, usage |-> 3, peak |-> 0, nonlocal |-> 0,
   pair |-> FALSE, draft |-> TRUE, rechecked |-> TRUE, retries |-> 0,
   launch |-> FALSE, cleanStop |-> FALSE]
CacheInit == [phase |-> "save", ram |-> 0, tips |-> {}, transfer |-> 0,
              visible |-> 0, complete |-> FALSE, id |-> 1]
\* Multi-round chat turn (round=0 external <self> + internal round=1/2 tool/write
\* continuations) followed by next external turn stripping <self> back to extPrompt.
AnchorInit == [phase |-> "r0", extPrompt |-> 4090, lastPrompt |-> 4090,
               pos |-> 4090, ckpt |-> 3840, anchor |-> 0, replayable |-> FALSE]
\* Keep the interleaved exclusive launch. The CoW case starts one fence
\* earlier with a stable donor and two free pages for the private tails.
JoinedInit(cow) ==
  LET m == 0 :> <<1,3>> @@ 1 :> (IF cow THEN <<>> ELSE <<2,4>>)
      spare == IF cow THEN {2,4} ELSE {}
  IN [PageInit EXCEPT !.map = m, !.free = spare,
        !.reserved = IF cow THEN (0 :> 3 @@ 1 :> 0) ELSE Both(2),
        !.ref = [p \in Pages |-> IF p \in spare THEN 0 ELSE 1]] @@
     [phase |-> IF cow THEN (0 :> "live" @@ 1 :> "idle") ELSE Both("submitted"),
      cow |-> cow, fence |-> FALSE, barrier |-> FALSE,
      leases |-> IF cow THEN {0} ELSE S, epoch |-> 1, pressure |-> FALSE, shed |-> FALSE,
      request |-> [i \in S |-> i+1], archived |-> {}, visible |-> Both(0), cancelled |-> {},
      rows |-> [p \in Pages |-> IF cow /\ p \in {1,3} THEN <<1,1,256*((p+1) \div 2)>>
                                ELSE <<>>]]
\* Owner projection. One page represents one bounded extension. At each
\* edge the next verify32 crosses the current mapping. The second lane
\* may own the same immutable first page, with no writes to either ring.
\* strict also represents a turn that protects a resident draft (an image
\* request). Both policies must roll back rather than shed under pressure.
WindowInit(cow, strict) ==
  [PageInit EXCEPT !.map[0] = <<1>>, !.reserved[0] = 1,
    !.map[1] = IF cow THEN <<1>> ELSE <<>>, !.reserved[1] = IF cow THEN 1 ELSE 0,
    !.shared = Both(IF cow THEN 1 ELSE 0), !.free = Pages \ {1},
    !.ref[1] = IF cow THEN 2 ELSE 1] @@
  [phase |-> "plan", capacity |-> 1, pos |-> 256, wanted |-> 0,
   checkpoint |-> 256, trimmed |-> FALSE, epoch |-> 1, bound |-> 1,
   high |-> 0, rejected |-> FALSE, wasHot |-> ~cow, strict |-> strict,
   draft |-> TRUE, pressure |-> FALSE, rechecked |-> FALSE]
\* Solo reload projection. Two representative planes stand for the 52
\* independently replaced arrays. Cold drops the old tail only after
\* archive + reset. A hot continuation retains both IDs even across holes.
ReclaimInit(cold, last) ==
  [phase |-> "boundary", cold |-> cold, last |-> last, archived |-> FALSE,
   map |-> <<1,last>>, capacity |-> 4, planes |-> <<4,4>>, next |-> 1,
   draft |-> FALSE, fits |-> FALSE, nonlocal |-> hardCap]
\* plan_turn. In normalized units the mandatory map needs two pages,
\* stepped growth three, amortized growth four. One old plane overlaps
\* ordinary growth. Elective growth must fit with ALL old storage still
\* charged plus the secondary, even if the allocator returns nothing.
\* free is measured after the runtime and solo safety reserves.
TierInit(free) ==
  [phase |-> "plan", free |-> free, old |-> 1, secondary |-> 1,
   capacity |-> 1, mapped |-> 1, peak |-> 0]
Tier ==
  \/ /\ x.phase="plan"
     /\ LET elective == 4 + x.secondary - (IF Bug="creditRetired" THEN x.old ELSE 0)
            n == CASE x.free >= elective -> 4
                   [] x.free >= 3 -> 3
                   [] x.free >= 2 /\ Bug # "forcePadding" -> 2
                   [] OTHER -> 1
        IN x' = [x EXCEPT !.capacity=n, !.phase=IF n=1 THEN "done" ELSE "map",
                          !.peak=IF n=4 THEN n+x.secondary ELSE n-x.old+1]
  \/ /\ x.phase="map"
     /\ x' = [x EXCEPT !.mapped=IF Bug="mapSpare" THEN x.capacity ELSE 2, !.phase="done"]
TierSafe == IF mode="tier" THEN
  /\ (x.capacity>1 => x.peak<=x.free)
  /\ x.mapped<=Min(x.capacity,2)
  /\ (x.phase="done" /\ x.free>=2 => x.mapped=2)
  ELSE TRUE
Init == \/ mode = "joined" /\ \E cow \in BOOLEAN : x = JoinedInit(cow)
        \/ mode = "client" /\ \E i \in S, kind \in {"solo","pair","cow"},
                                  at \in {"prefill","decode","verify","transfer"} :
             /\ (kind # "solo" \/ i=0)
             /\ x = ClientInit(i,kind,at)
        \/ mode = "tier" /\ \E free \in 1..6 : x = TierInit(free)
        \/ mode = "reclaim" /\ \E cold \in BOOLEAN, last \in {2,3} : x = ReclaimInit(cold,last)
        \/ mode = "window" /\ \E cow, strict \in BOOLEAN : x = WindowInit(cow, strict)
        \/ mode = "pool" /\ x = PoolInit
        \/ mode = "commit" /\ x = CommitInit
        \/ mode = "ring" /\ x = RingInit
        \/ mode = "switch" /\ x = SwitchInit
        \/ mode = "pressure" /\ x = PressureInit
        \/ mode = "cache" /\ x = CacheInit
        \/ mode = "anchor" /\ x = AnchorInit

\* v3.2.0 contract for BatchPages::reserve/map. Only a live, fenced
\* donor supplies complete, matching logical pages. Record a denial as a
\* transition too, so double charging cannot hide behind a disabled action.
Borrow(i,h,r) ==
  LET d == 1-i
      prefix == SubSeq(x.map[d],1,h)
      charge == x.reserved[d] + r - (IF Bug="doubleCharge" THEN 0 ELSE h)
  IN IF charge > N THEN [x EXCEPT !.denied = <<x.reserved[d],r,h>>]
     ELSE [x EXCEPT !.map[i] = prefix, !.reserved[i] = r, !.shared = Both(h),
            !.ref = [p \in Pages |-> IF p \in Range(prefix) THEN x.ref[p]+1 ELSE x.ref[p]]]

MapPage(a,i,p) ==
  [a EXCEPT !.map[i] = Append(@,p), !.ref[p] = @+1, !.free = @ \ {p}]

\* Snapshot the physical IDs at pin time. A premature unmap must not
\* erase the evidence of an outstanding archive read.
Pin(i) == [x EXCEPT !.pins = @ \cup {i}, !.pinned[i] = Range(x.map[i])]
Unpin(i) == [x EXCEPT !.pins = @ \ {i}, !.pinned[i] = {}]

\* BatchPages::retire/reclaim. Unsharing leaves the survivor's map and
\* reservation intact, including its original prefix contents.
Unmap(i) ==
  LET held == Range(x.map[i])
      reclaim == {p \in held : x.ref[p]=1 \/ Bug="freeShared"}
  IN [x EXCEPT !.map[i] = <<>>, !.reserved[i] = 0,
       !.shared = Both(0), !.free = @ \cup reclaim,
       !.ref = [p \in Pages |-> IF p \in held THEN x.ref[p]-1 ELSE x.ref[p]]]
Release(i) == [Unmap(i) EXCEPT !.phase[i]="idle"]

\* abort resumes the suspended stack before release. A failed fence, a
\* pending transfer or a speculative write can only unwind destructively.
\* A successful archive assumes space and a valid matching host snapshot.
Client ==
  LET i == x.lane IN
  \/ /\ x.phase="cancel"
     /\ \E fenceOK \in BOOLEAN :
       LET fault == ~fenceOK \/ x.at \in {"verify","transfer"}
           wipe == fault \/ Bug="wipeCleanCancel"
       IN x' = [x EXCEPT !.fault=fault, !.pos=IF wipe THEN 0 ELSE @,
                 !.checkpoint=IF wipe THEN 0 ELSE @, !.anchor=IF wipe THEN 0 ELSE @,
                 !.phase=IF wipe THEN "retire" ELSE IF x.kind="solo" THEN "retry" ELSE "copy"]
  \/ /\ x.phase="copy"
     /\ x' = [Pin(i) EXCEPT !.phase="detach"]
  \/ /\ x.phase="detach" /\ i \in x.pins
     /\ x' = [Unpin(i) EXCEPT !.archive=x.checkpoint, !.phase="retire"]
  \/ /\ x.phase="retire" /\ i \notin x.pins
     /\ x' = [Unmap(i) EXCEPT !.pos=0, !.checkpoint=0, !.anchor=0, !.phase="retry"]
  \/ /\ x.phase="retry"
     /\ x' = [x EXCEPT !.cached=Max(x.pos,x.archive), !.phase="done"]

CleanCancelPreservesKV == IF mode="client" THEN
  LET i == x.lane IN
  /\ x.map[1-i]=PeerMap(x.kind)
  /\ (~x.fault /\ x.phase \in {"retry","done"} =>
      IF x.kind="solo" THEN
        x.pos=x.committed /\ x.checkpoint=512 /\ x.anchor=256 /\ x.map[i]=Committed.map /\
        x.high=(IF x.at="prefill" THEN x.pos ELSE x.pos+15)
      ELSE x.archive=512 /\ x.map[i]= <<>> /\ x.pos=0)
  /\ (~x.fault /\ x.phase="done" =>
      x.cached=(IF x.kind="solo" THEN x.committed ELSE 512))
  ELSE TRUE

\* As in BatchPages::map, extend a contiguous run when possible,
\* otherwise take the first free ID. Keep all first-page placements.
Extension(i) ==
  LET p == x.map[i][Len(x.map[i])]+1 IN
  IF p \in x.free THEN p ELSE CHOOSE q \in x.free : \A r \in x.free : q<=r

Pool(i) ==
  LET d == 1-i IN
  \/ /\ x.phase[i] = "idle" /\ x.next <= 3
     /\ \E r \in (IF x.next=3 THEN {3} ELSE IF x.next=2 /\ x.phase[d]="idle" THEN {2,3} ELSE {2}) :
       /\ (IF Bug = "mappedOnly" THEN x.free # {} ELSE x.reserved[d]+r <= N)
       /\ \E p \in (IF Bug = "alias" THEN Pages ELSE x.free) :
          x' = [MapPage(x,i,p) EXCEPT !.phase[i] = "write", !.origin[i] = <<x.next>>,
                 !.next = @+1, !.ticket[i] = x.next, !.reserved[i] = r,
                 !.graph[i] = IF Bug = "stale" THEN @ ELSE x.epoch[i]]
  \/ /\ x.phase[i] = "idle" /\ x.next=3 /\ x.denied= <<>>
     /\ x.phase[d] = "live" /\ Len(x.map[d]) >= 2
     /\ \E h \in 1..2 :
          LET a == Borrow(i,h,3) IN
          x' = IF a.denied # <<>> THEN a
               ELSE [a EXCEPT !.phase[i] = "live", !.origin[i] = SubSeq(x.origin[d],1,h),
                     !.next = @+1, !.ticket[i] = x.next, !.graph[i] = x.epoch[i]]
  \/ /\ x.phase[i] = "live" /\ Len(x.map[i]) < x.reserved[i]
     /\ x.free # {}
     /\ x' = [MapPage(x,i,Extension(i)) EXCEPT !.phase[i] = "write",
                !.origin[i] = Append(@,x.ticket[i])]
  \* Mapping precedes the physical write. Even the first write must have
  \* exclusive ownership in the pre-state.
  \/ /\ x.phase[i] = "write"
     /\ LET p == x.map[i][Len(x.map[i])] IN
        x' = [x EXCEPT !.phase[i] = "live", !.tags[p] = x.ticket[i],
                !.badWrite = @ \/ ~Writable(i,{p})]
  \* An optional full restore (Engine::transfer_full_prefix) before
  \* archival must reject the entire copy if any page is shared.
  \/ /\ x.phase[i] = "live"
     /\ \E restore \in BOOLEAN :
         LET copy == restore /\ (x.shared[i]=0 \/ Bug="writeShared") IN
         x' = [Pin(i) EXCEPT !.phase[i] = "archive",
               !.badWrite = @ \/ (copy /\ ~Writable(i,Range(x.map[i])))]
  \/ /\ x.phase[i] = "archive"
     /\ x' = [Unpin(i) EXCEPT !.phase[i] = "retiring"]
  \/ /\ (x.phase[i] = "retiring" \/ (Bug = "early" /\ x.phase[i] = "archive"))
     /\ x' = [Release(i) EXCEPT !.ticket[i] = 0, !.origin[i] = <<>>, !.epoch[i] = @+1,
               !.tags = [p \in Pages |-> IF p \in Range(x.map[i]) /\ x.ref[p]=1
                                          THEN 0 ELSE x.tags[p]]]

\* Slot-local prefill, propose/submit_pair, target-first walk, gather,
\* inject, publish. The real host replay exhausts all 256 count pairs.
Prefill(i) ==
  /\ x.phase[i] = "prefill"
  /\ x' = [x EXCEPT !.pos[i] = @ + 256,
                    !.phase[i] = IF x.pos[i]+256 = Base(i) THEN "ready" ELSE @]
Verify ==
  /\ x.phase = Both("ready")
  /\ x' = [x EXCEPT !.phase = Both("walk"),
            !.high = [i \in S |-> x.pos[i]+16],
            !.tag = [i \in S |-> <<1,i+1,x.pos[IF Bug="position" THEN 0 ELSE i]>>]]
Walk(i) ==
  /\ x.phase[i] = "walk"
  /\ \E n \in {1,8,16} :
    x' = [x EXCEPT !.phase[i] = "inject", !.accepted[i] = n,
          !.rng[IF Bug="rng" THEN 1-i ELSE i] = @+n, !.drawn[i] = n]
Inject(i) ==
  /\ x.phase[i] = "inject"
  /\ x' = [x EXCEPT !.phase[i] = "publish", !.inputs[i] = x.accepted[i],
          !.feature[i] = IF Bug="offset" THEN 0 ELSE 16*i]
Publish(i) ==
  /\ x.phase[i] = "publish"
  /\ x' = [x EXCEPT !.phase[i] = "committed", !.pos[i] = @ + x.inputs[i],
                    !.published[i] = 1]
Rewind(i) ==
  /\ x.phase[i] = "committed"
  /\ \E n \in {1,x.accepted[i]} :
    x' = [x EXCEPT !.phase[i] = "done", !.pos[i] = Base(i)+n, !.inputs[i] = n]
Cancel(i) ==
  /\ x.phase[i] \in {"walk","inject","publish"}
  /\ x' = [x EXCEPT !.phase[i] = "done", !.cancelled = @ \cup {i},
             !.tag[i] = <<>>, !.inputs[i] = 0]

\* RingWrites::record/retains vs independent physical oldest-row oracle.
\* A speculative tail overwrites old rows even on decline. A failed rewind
\* restores the aligned checkpoint. Reload uses a full-capacity sentinel.
Ring ==
  \/ /\ x.phase = "ready"
     /\ x' = [x EXCEPT !.phase = "proposal", !.de = x.pos+16, !.df = x.pos+16-DraftCapacity]
  \/ /\ x.phase = "proposal"
     /\ \E w \in {1,16,32}, n \in {1,8,16,17,32} :
         /\ n <= w
         /\ x' = [x EXCEPT !.phase = "verify", !.width = w, !.rows = n,
              !.te = x.pos+(IF Bug="commitOnly" THEN n ELSE w), !.tf = x.pos+w-2304]
  \/ /\ x.phase = "verify"
     /\ x' = [x EXCEPT !.phase = "publish", !.pos = @+x.rows,
           !.de = Max(@, x.pos+x.rows), !.df = Max(@, x.pos+x.rows-DraftCapacity)]
  \* Engine::generate: capture the crossed decode boundary, then restore
  \* after later writes displace the live window. A target-only snapshot
  \* leaves a full-capacity sentinel, requiring 2048 fresh draft rows.
  \/ /\ x.phase = "publish" /\ x.draft
     /\ LET boundary == 4096
            captured == x.de-boundary <= DraftSlack
        IN /\ boundary <= x.pos /\ x.de-boundary <= 32
           /\ x' = [x EXCEPT !.phase = "turnRewind", !.pos = boundary,
                    !.saved = boundary, !.te = boundary+256, !.tf = boundary-2048,
                    !.de = boundary + (IF captured THEN DraftSlack ELSE DraftCapacity),
                    !.df = IF captured THEN boundary-2048 ELSE boundary]
  \/ /\ x.phase = "publish"
     /\ \E p \in {3840,4087,4088,x.pos} :
          x' = [x EXCEPT !.phase = "rewind", !.pos = p,
           !.tf = IF x.te-p > 256 THEN p-2048 ELSE @,
           !.te = IF @-p > 256 THEN p+256 ELSE @]
  \* After the in-turn rollback (possibly zero), Pi strips <self> from
  \* the next prompt. Keep speculative writes past the committed prefix.
  \/ /\ x.phase = "rewind" /\ x.draft /\ x.pos-120 >= x.saved
     /\ x' = [x EXCEPT !.phase = "turnRewind", !.pos = @-120]
  \/ /\ x.phase \in {"rewind","turnRewind"}
     /\ x' = [x EXCEPT !.phase = "shed", !.draft = FALSE, !.df = x.pos]
  \/ /\ x.phase = "shed"
     /\ x' = [x EXCEPT !.phase = "done", !.draft = TRUE, !.de = x.pos+DraftCapacity]

\* FIFO epochs A,A,B,A. A switch must wait for both outstanding leases.
Model(r) == IF r <= 2 THEN 1 ELSE r-1
Switch ==
  \/ /\ x.queue # <<>>
     /\ LET r == Head(x.queue) IN
       \/ /\ Model(r) = x.epoch /\ Cardinality(x.leases)<2 /\ ~x.barrier
          /\ x' = [x EXCEPT !.leases = @ \cup {r}, !.queue = Tail(@)]
       \/ /\ Model(r) # x.epoch /\ ~x.barrier
          /\ x' = [x EXCEPT !.barrier = TRUE]
       \/ /\ x.barrier /\ (x.leases = {} \/ Bug = "lease")
          /\ x' = [x EXCEPT !.epoch = Model(r), !.barrier = FALSE]
       \/ /\ x.barrier /\ Len(x.queue)>1 /\ Bug = "bypass"
          /\ x' = [x EXCEPT !.bypass = TRUE, !.queue = <<r>>]
       \/ /\ ~x.barrier
          /\ x' = [x EXCEPT !.queue = Tail(@), !.done = @ \cup {r}]
  \/ \E r \in x.leases :
       x' = [x EXCEPT !.leases = @ \ {r}, !.done = @ \cup {r}]

\* admit and ensure_window: model map publication at commit, hiding
\* provisional uploads. Each trimmed telemetry read is an environment choice.
\* A failed first admission keeps its previous mapping. Later failures
\* stop the lane before another write. The peer map never moves.
Window ==
  \/ /\ x.phase = "plan"
     /\ x' = [x EXCEPT !.phase = "resize", !.trimmed = FALSE, !.rechecked = FALSE,
               !.wanted = IF Bug="eager" THEN N ELSE Len(x.map[0])+1]
  \/ /\ x.phase = "resize"
     /\ \E ok \in BOOLEAN :
        x' = [x EXCEPT !.phase = IF ok THEN "check" ELSE "rollback",
               !.epoch = @+1, !.capacity = IF ok THEN x.wanted ELSE @]
  \/ /\ x.phase = "check"
     /\ \E pressure \in BOOLEAN :
        x' = [x EXCEPT !.trimmed = Bug # "untrimmed", !.bound = x.epoch, !.pressure = pressure,
               !.phase = IF ~pressure THEN "map"
                         ELSE IF x.reserved[1]=0 /\ x.draft /\ ~x.strict /\ Bug # "skipShed"
                              THEN "shed" ELSE "rollback"]
  \/ /\ x.phase = "shed"
     /\ x' = [x EXCEPT !.draft = FALSE, !.phase = IF Bug="skipRecheck" THEN "map" ELSE "recheck"]
  \/ /\ x.phase = "recheck"
     /\ \E pressure \in BOOLEAN :
        x' = [x EXCEPT !.pressure = pressure, !.rechecked = TRUE,
               !.phase = IF pressure THEN "rollback" ELSE "map"]
  \/ /\ x.phase = "rollback"
     /\ LET drop == Bug="wipeHot" /\ x.wasHot /\ x.pos=256 IN
        x' = [x EXCEPT !.phase = "done", !.rejected = TRUE,
               !.checkpoint = IF drop THEN 0 ELSE @, !.pos = IF drop THEN 0 ELSE @]
  \/ /\ x.phase = "map"
     /\ LET a == IF Bug="skipMap" THEN x ELSE MapPage(x,0,Extension(0)) IN
        x' = [a EXCEPT !.reserved[0] = x.wanted, !.phase = "launch"]
  \/ /\ x.phase = "launch"
     /\ x' = [x EXCEPT !.high = x.pos+32, !.pos = @+256,
               !.badWrite = ~Writable(0,{x.map[0][x.pos \div 256 + 1]}),
               !.phase = IF x.pos+256 = 256*N THEN "done" ELSE "plan"]
WindowBound == IF mode="window" THEN x.phase="resize" =>
  x.wanted <= x.pos \div 256 + 1 ELSE TRUE
WindowMapped == IF mode="window" THEN
  /\ x.reserved[0]+x.reserved[1]-x.shared[0] <= x.capacity
  /\ x.high <= 256*Len(x.map[0])
  /\ (x.phase="launch" => x.bound=x.epoch /\ x.pos+32 <= 256*Len(x.map[0]))
  ELSE TRUE
HotRollback == IF mode="window" THEN x.wasHot /\ x.rejected =>
  x.pos>=256 /\ x.checkpoint=256 /\ x.map[0][1]=1 ELSE TRUE
TrimBeforeCheck == IF mode="window" THEN x.phase="map" => x.trimmed ELSE TRUE
PostGrowRecovery == IF mode="window" THEN
  /\ (x.phase="rollback" /\ x.pressure /\ x.wasHot /\ ~x.strict => ~x.draft)
  /\ (~x.draft => x.wasHot /\ ~x.strict)
  /\ (x.phase="map" => ~x.pressure)
  /\ (x.rechecked /\ x.phase="rollback" => x.pressure)
  ELSE TRUE

\* Phase::Cold is an owner fence. Model only reloads that need reclaim.
\* A plane copy publishes its pointer atomically or fails with OOM. The
\* post-trim LOCAL/DXGI verdict is independent of the projected saving.
Reclaim ==
  \/ /\ x.phase="boundary"
     /\ x' = [x EXCEPT !.phase="size", !.archived=x.cold /\ Bug # "earlyTrim",
                       !.map=IF x.cold THEN <<1>> ELSE @]
  \/ /\ x.phase="size"
     /\ x' = [x EXCEPT !.phase="copy", !.capacity=IF Bug="logicalOnly" THEN Len(x.map)
                        ELSE IF Bug="lateBound" THEN @ ELSE x.map[Len(x.map)]]
  \/ /\ x.phase="copy"
     /\ \/ x' = [x EXCEPT !.phase="sample"]
        \/ x' = [x EXCEPT !.planes[x.next]=IF Bug="logicalOnly" THEN Len(x.map) ELSE x.map[Len(x.map)],
                          !.next=@+1, !.phase=IF x.next=2 THEN "sample" ELSE "copy"]
  \/ /\ x.phase="sample"
     /\ \E ok \in BOOLEAN, n \in {hardCap-1,hardCap} :
        x' = [x EXCEPT !.fits=ok, !.nonlocal=n, !.phase="done",
                       !.draft=Bug="projectedReload" \/ (ok /\ n<hardCap)]
ReclaimSafe == IF mode="reclaim" THEN
  /\ (x.archived \/ x.map = <<1,x.last>>)
  /\ Range(x.map) \subseteq 1..x.capacity
  /\ \A j \in 1..2 : x.capacity <= x.planes[j]
  ELSE TRUE
ReloadRechecked == IF mode="reclaim" THEN x.draft => x.fits /\ x.nonlocal<hardCap ELSE TRUE

\* EngineBatchBackend::step at a fenced Decode boundary. LOCAL is normalized
\* after reserves. NON_LOCAL straddles the exact byte cap. Each query can
\* change independently. draft denotes a draft eligible for shedding.
LaunchSample ==
  /\ x.phase \in {"running","trim","postShed","retry"}
  /\ \E b \in {3,4,6}, n \in {hardCap-1,hardCap} :
     LET ok == x.usage <= b /\ (Bug="ignoreHardCap" \/ n < hardCap)
         next == CASE ok -> "done"
                   [] x.phase="running" -> "trim"
                   [] x.phase="retry" -> "retire"
                   [] x.draft -> "shed"
                   [] OTHER -> "wait"
     IN x' = [x EXCEPT !.budget = b, !.nonlocal = n, !.rechecked = TRUE,
              !.launch = ok, !.phase = next, !.cleanStop = next="retire" /\ ~x.pair]

Pressure ==
  \/ /\ x.phase = "admit"
     /\ \E b \in {4,5,6} :
       LET fits == 5 + (IF Bug="peak" THEN 0 ELSE 1) <= b IN
       x' = [x EXCEPT !.budget = b, !.peak = IF fits THEN 6 ELSE 3,
                  !.phase = IF fits THEN "grow" ELSE "done"]
  \/ /\ x.phase = "grow"
     /\ \E ok, pair, draft \in BOOLEAN :
       x' = [x EXCEPT !.usage = IF ok THEN 5 ELSE 3, !.peak = 0,
                       !.pair = pair, !.draft = draft,
                       !.phase = IF ok THEN "running" ELSE "done"]
  \/ LaunchSample
  \/ /\ x.phase = "shed"
     /\ x' = [x EXCEPT !.draft = FALSE, !.usage = @-1, !.rechecked = FALSE,
              !.launch = Bug="skipLaunchRecheck",
              !.phase = IF Bug="skipLaunchRecheck" THEN "done" ELSE "postShed"]
  \/ /\ x.phase = "wait" /\ x.retries = 0
     /\ x' = [x EXCEPT !.retries = @+1, !.phase = "retry"]
  \* Scheduler cancel followed by release. Only a solo clean stop stays hot.
  \/ /\ x.phase = "retire"
     /\ LET wipe == ~x.cleanStop \/ Bug="wipeCleanStop" IN
        x' = [x EXCEPT !.phase = "done", !.pos = IF wipe THEN 0 ELSE @,
              !.checkpoint = IF wipe THEN 0 ELSE @, !.anchor = IF wipe THEN 0 ELSE @,
              !.map = IF wipe THEN <<>> ELSE @]

\* transfer_full_prefix, archive_snapshot and atomic DiskKVCache::save/load.
Cache ==
  \/ /\ x.phase = "save"
     /\ x' = [x EXCEPT !.phase = "copy", !.transfer = x.id]
  \/ /\ x.phase = "copy"
     /\ \E ok \in BOOLEAN :
         x' = [x EXCEPT !.phase = "disk", !.ram = IF ok THEN x.transfer ELSE @,
                         !.transfer = 0]
  \/ /\ x.phase = "disk"
     /\ \E ok \in BOOLEAN :
          x' = [x EXCEPT !.tips = IF ok /\ x.ram = x.id THEN @ \cup {x.id} ELSE @,
              !.phase = IF x.id = 1 THEN "save" ELSE "lookup", !.id = 2]
  \/ /\ x.phase = "lookup"
     /\ \E id \in {1,2} :
         x' = [x EXCEPT !.id = id, !.transfer = id,
                 !.phase = IF id = x.ram \/ id \in x.tips THEN "restore" ELSE "done"]
  \/ /\ x.phase = "restore"
     /\ \E ok \in BOOLEAN :
       x' = [x EXCEPT !.complete = ok, !.phase = "done",
                    !.visible = IF ok \/ Bug="partial" THEN x.transfer ELSE 0]

\* Multi-round capture_checkpoint + external turn anchor retention.
\* Internal rounds (!req.external) must preserve lastPrompt = extPrompt so
\* replay_anchor stays < extPrompt when the next turn strips <self>.
AnchorStep(boundary, limit) ==
  LET keepAnchor == x.ckpt > 0 /\ (x.replayable \/ (boundary >= limit /\ x.ckpt < limit)) IN
  [x EXCEPT !.anchor = IF keepAnchor THEN x.ckpt ELSE @,
            !.ckpt = boundary, !.replayable = FALSE]

Anchor ==
  \/ /\ x.phase = "r0"
     /\ \E b \in {0, 4096, 4352} :
        LET st == IF b = 0 THEN x ELSE AnchorStep(b, x.lastPrompt)
            p1 == IF b = 0 THEN 4093 ELSE b + 10
        IN x' = [st EXCEPT !.phase = "r1", !.pos = p1,
                 !.lastPrompt = IF Bug = "overwriteAnchor" THEN p1 ELSE x.lastPrompt]
  \/ /\ x.phase = "r1"
     /\ LET b == IF x.ckpt < 4096 THEN 4096 ELSE x.ckpt + 256
            limit == IF Bug = "overwriteAnchor" THEN x.pos ELSE x.lastPrompt
            st == AnchorStep(b, limit)
        IN x' = [st EXCEPT !.phase = "r2", !.pos = b + 10,
                 !.lastPrompt = IF Bug = "overwriteAnchor" THEN b + 10 ELSE x.lastPrompt]
  \/ /\ x.phase = "r2"
     /\ LET b == x.ckpt + 256
            limit == IF Bug = "overwriteAnchor" THEN x.pos ELSE x.lastPrompt
            st == AnchorStep(b, limit)
        IN x' = [st EXCEPT !.phase = "turnNext", !.pos = b + 20]
  \/ /\ x.phase = "turnNext"
     /\ x' = [x EXCEPT !.phase = "done"]

\* Coupled lifetime projection. The two exclusive rows witness opposite
\* sides of a page edge. CoW retains two full donor pages and submits
\* one private suffix per slot. Only the fence writes the submitted rows.
RowTag(i,j) ==
  IF x.cow /\ j<=2 THEN <<1,1,256*j>>
  ELSE <<1,i+1,Base(i)+(IF j=1 THEN 0 ELSE 15)>>
Targets(i) == Range(SubSeq(x.map[i],x.shared[i]+1,Len(x.map[i])))
JoinedSubmit ==
  /\ x.phase[0]="live" /\ x.phase[1]="idle"
  /\ LET a == Borrow(1,2,3) IN
     x' = IF a.denied # <<>> THEN [a EXCEPT !.phase[0]="submitted"]
          ELSE [MapPage(MapPage(a,0,2),1,4) EXCEPT !.leases = S, !.phase = Both("submitted")]
JoinedRun ==
  \/ /\ ~x.fence
     /\ x' = [x EXCEPT !.fence = TRUE,
          !.badWrite = @ \/ (\E i \in x.leases : ~Writable(i,Targets(i))),
          !.rows = [p \in Pages |->
             IF p \in Targets(0) \cup Targets(1)
             THEN LET i == CHOOSE s \in S : p \in Targets(s)
                      j == CHOOSE k \in DOMAIN x.map[i] : x.map[i][k]=p
                  IN RowTag(i,j)
             ELSE x.rows[p]],
          !.phase = [i \in S |-> IF i \notin x.leases THEN "idle"
                       ELSE IF i \in x.cancelled THEN "retire" ELSE "walk"]]
  \/ /\ ~x.barrier
     /\ x' = [x EXCEPT !.barrier = TRUE]
  \/ /\ ~x.pressure /\ x.leases # {}
     /\ x' = [x EXCEPT !.pressure = TRUE]
  \/ /\ x.pressure /\ x.fence /\ ~x.shed
     /\ x' = [x EXCEPT !.shed = TRUE]
  \/ \E i \in x.leases :
     \/ /\ x.phase[i] \in {"submitted","walk","publish"} /\ i \notin x.cancelled
        /\ x' = [x EXCEPT !.cancelled = @ \cup {i},
                 !.phase[i] = IF x.fence THEN "retire" ELSE @]
     \/ /\ x.phase[i] = "walk"
        /\ x' = [x EXCEPT !.phase[i] = "publish"]
     \/ /\ x.phase[i] = "publish" /\ (~x.pressure \/ x.shed)
        /\ x' = [Pin(i) EXCEPT !.phase[i] = "archive", !.visible[i] = x.request[i]]
     \/ /\ x.phase[i] = "archive"
        /\ x' = [Unpin(i) EXCEPT !.phase[i] = "retire", !.archived = @ \cup {x.request[i]}]
     \/ /\ x.phase[i] = "retire" /\ x.fence /\ i \notin x.pins
        /\ x' = [Release(i) EXCEPT !.leases = @ \ {i}, !.visible[i] = 0]
  \/ /\ x.barrier /\ x.leases = {} /\ x.epoch = 1
     /\ x' = [x EXCEPT !.epoch = 2]
Joined == IF x.phase[0]="live" THEN JoinedSubmit ELSE JoinedRun

JoinedSafety == IF mode="joined" THEN
  /\ (x.epoch = 2 => x.leases = {} /\ x.fence /\ x.free = Pages /\ x.pins = {})
  /\ (~x.fence /\ x.phase[0] # "live" /\ x.denied = <<>> => x.leases=S /\ x.free={})
  /\ x.pins \subseteq x.leases
  /\ \A i \in S :
    /\ (i \in x.cancelled => x.visible[i]=0 /\ x.request[i] \notin x.archived)
    /\ (i \in x.leases <=> x.map[i] # <<>>)
    /\ (x.visible[i] # 0 => x.visible[i]=x.request[i] /\ i \in x.leases /\
          \A j \in DOMAIN x.map[i] : x.rows[x.map[i][j]]=RowTag(i,j))
  ELSE TRUE

Terminal == CASE mode="joined" -> x.epoch=2
              [] mode="pool" -> x.next=4 /\ x.phase=Both("idle")
              [] mode="commit" -> x.phase=Both("done")
              [] mode="switch" -> x.queue= <<>> /\ x.leases={}
              [] OTHER -> x.phase="done"
Work == /\ UNCHANGED mode
        /\ CASE mode="joined" -> Joined
             [] mode="client" -> Client
             [] mode="pool" -> \E i \in S : Pool(i)
             [] mode="commit" -> Verify \/ \E i \in S :
                    Prefill(i) \/ Walk(i) \/ Inject(i) \/ Publish(i) \/ Rewind(i) \/ Cancel(i)
             [] mode="ring" -> Ring
             [] mode="switch" -> Switch
             [] mode="cache" -> Cache
             [] mode="anchor" -> Anchor
             [] mode="window" -> Window
             [] mode="reclaim" -> Reclaim
             [] mode="tier" -> Tier
             [] OTHER -> Pressure
Next == Work \/ (Terminal /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Work)
RequestTerminates == <>Terminal
DrainCompletes == (IF mode \in {"switch","joined"} THEN x.barrier ELSE FALSE) ~> Terminal
DecodeProgress == \A i \in S : (IF mode="commit" THEN x.phase[i]="walk" ELSE FALSE)
                                  ~> (IF mode="commit" THEN x.phase[i]="done" ELSE TRUE)

HasPages == mode \in {"pool","joined","window","client"}
NoAliasing == IF HasPages THEN
  LET h == x.shared[0] IN
  /\ x.shared = Both(h) /\ h \in 0..Min(Len(x.map[0]),Len(x.map[1]))
  /\ \A i \in S : Cardinality(Range(x.map[i])) = Len(x.map[i])
  /\ \A j \in DOMAIN x.map[0], k \in DOMAIN x.map[1] :
       (x.map[0][j] = x.map[1][k]) <=> (j=k /\ j<=h)
  ELSE TRUE
PageConservation == IF HasPages THEN
  /\ \A i \in S : Range(x.map[i]) \subseteq Pages
  /\ \A p \in Pages : x.ref[p] = Cardinality(Owners(p))
  /\ x.free = {p \in Pages : x.ref[p]=0}
  /\ \A i \in x.pins : x.pinned[i] \cap x.free = {}
  ELSE TRUE
ArchivePinSound == IF HasPages THEN
  \A i \in x.pins : x.pinned[i] # {} /\ x.pinned[i] = Range(x.map[i])
  ELSE TRUE
PhysicalReserved == Cardinality(Range(x.map[0]) \cup Range(x.map[1]))
                    + (x.reserved[0]-Len(x.map[0])) + (x.reserved[1]-Len(x.map[1]))
AggregateCapacity == IF HasPages THEN
  /\ \A i \in S : Len(x.map[i]) <= x.reserved[i]
  /\ PhysicalReserved = x.reserved[0]+x.reserved[1]-x.shared[0]
  /\ PhysicalReserved <= N
  ELSE TRUE
SharedReadOnly == IF HasPages THEN ~x.badWrite ELSE TRUE
\* A refusal must actually exceed physical capacity. In particular the
\* mandatory Joined request (3,3,2) consumes exactly four pages.
AdmissionExact == IF HasPages THEN
  x.denied # <<>> => x.denied[1]+x.denied[2]-x.denied[3] > N
  ELSE TRUE
ReservationSound == CASE HasPages -> \A i \in S : Len(x.map[i]) <= x.reserved[i]
                     [] mode="commit" -> \A i \in S : x.high[i] <= Base(i)+16
                     [] OTHER -> TRUE
GraphLifetime == IF mode="pool" THEN \A i \in S : x.phase[i] # "idle" => x.graph[i]=x.epoch[i] ELSE TRUE
CrossSlotIsolation == CASE mode="pool" -> \A i \in S :
    /\ Len(x.origin[i]) = Len(x.map[i])
    /\ \A j \in DOMAIN x.map[i] :
        (x.phase[i] # "write" \/ j < Len(x.map[i])) => x.tags[x.map[i][j]]=x.origin[i][j]
  [] mode="commit" -> \A i \in S : x.tag[i] \in {<<>>,<<1,i+1,Base(i)>>}
  [] OTHER -> TRUE
FeatureIsolation == IF mode="commit" THEN \A i \in S : x.feature[i] \in {-1,i*16} ELSE TRUE
CommitSound == IF mode="commit" THEN \A i \in S : x.published[i]>0 =>
              x.pos[i]=Base(i)+x.inputs[i] /\ x.inputs[i]<=x.accepted[i] ELSE TRUE
CancellationSafe == IF mode="commit" THEN \A i \in x.cancelled : x.published[i]=0 ELSE TRUE
PublishedMonotonic == IF mode="commit" THEN \A i \in S : x.published[i]<=x.inputs[i] ELSE TRUE
RNGIsolation == IF mode="commit" THEN x.rng=x.drawn ELSE TRUE
TargetRingSound == IF mode="ring" THEN x.te-x.pos<=256 => x.tf<=x.pos-2048 ELSE TRUE
DraftRingSound == IF mode="ring" THEN x.draft /\ x.de-x.pos<=DraftSlack => x.df<=x.pos-2048 ELSE TRUE
\* Safety alone is vacuous when the gate has to block proposals.
DraftAvailableAfterRewind == IF mode="ring" THEN x.phase="turnRewind" =>
  x.draft /\ x.de-x.pos<=256 /\ x.de-x.pos<=DraftSlack ELSE TRUE
AnchorSurvivesInternalRounds == IF mode="anchor" THEN x.phase="turnNext" =>
  x.anchor > 0 /\ x.anchor < x.extPrompt ELSE TRUE
CheckpointConsistent == IF mode="ring" THEN x.saved%256=0 /\ x.saved<=x.pos ELSE TRUE
LeaseSafety == IF mode="switch" THEN \A r \in x.leases : Model(r)=x.epoch ELSE TRUE
BarrierSafety == IF mode="switch" THEN ~x.bypass ELSE TRUE
ResizePeak == IF mode="pressure" THEN x.peak<=x.budget ELSE TRUE
PressureStopsLaunch == IF mode="pressure" THEN
  /\ (x.launch => x.rechecked /\ x.usage<=x.budget /\ x.nonlocal<hardCap)
  /\ x.retries <= 1
  /\ (x.phase="retire" => x.retries=1 /\ ~x.launch /\ (x.cleanStop <=> ~x.pair))
  ELSE TRUE
CleanStopPreservesKV == IF mode="pressure" THEN x.cleanStop =>
  ~x.launch /\ x.pos=Committed.pos /\ x.checkpoint=Committed.checkpoint /\
  x.anchor=Committed.anchor /\ x.map=Committed.map ELSE TRUE
DiskAtomicity == IF mode="cache" THEN x.visible=0 \/ (x.complete /\ x.visible=x.id) ELSE TRUE
ExceptionClean == CASE mode="commit" -> \A i \in x.cancelled : x.tag[i]= <<>> /\ x.inputs[i]=0
                    [] mode="client" -> x.fault =>
                         x.pos=0 /\ x.checkpoint=0 /\ x.anchor=0 /\ x.archive=0 /\ x.cached=0
                    [] mode="cache" -> x.complete \/ x.visible=0
                    [] OTHER -> TRUE
=============================================================================
