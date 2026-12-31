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
PoolInit == [phase |-> Both("idle"), map |-> Both({}), free |-> Pages,
             ticket |-> Both(0), next |-> 1, pins |-> {}, reserved |-> Both(0),
             graph |-> Both(0), epoch |-> Both(0), tags |-> [p \in Pages |-> 0]]
CommitInit == [phase |-> Both("prefill"), pos |-> [i \in S |-> Base(i)-512],
               accepted |-> Both(0), rng |-> Both(0), drawn |-> Both(0),
               feature |-> Both(-1), published |-> Both(0), tag |-> Both(<<>>),
               inputs |-> Both(0), cancelled |-> {}, high |-> Both(0)]
RingInit == [phase |-> "ready", pos |-> 4088, width |-> 0, rows |-> 0,
             te |-> 4088, de |-> 4088, tf |-> 4088-2304, df |-> 4088-2064,
             saved |-> 3840, draft |-> TRUE]
SwitchInit == [queue |-> <<1,2,3,4>>, leases |-> {}, done |-> {},
               epoch |-> 1, barrier |-> FALSE, bypass |-> FALSE]
PressureInit == [phase |-> "admit", budget |-> 6, usage |-> 3, peak |-> 0,
                 draft |-> TRUE, pressure |-> FALSE, launch |-> FALSE]
CacheInit == [phase |-> "save", ram |-> 0, tips |-> {}, transfer |-> 0,
              visible |-> 0, complete |-> FALSE, id |-> 1]
JoinedInit == [phase |-> Both("submitted"), fence |-> FALSE, barrier |-> FALSE,
               leases |-> S, epoch |-> 1, pressure |-> FALSE, shed |-> FALSE,
               request |-> [i \in S |-> i+1], archived |-> {}, pins |-> {},
               free |-> {}, visible |-> Both(0), cancelled |-> {},
               owner |-> [p \in Pages |-> (p-1)%2],
               rows |-> [p \in Pages |-> <<>>]]
Init == \/ mode = "joined" /\ x = JoinedInit
        \/ mode = "pool" /\ x = PoolInit
        \/ mode = "commit" /\ x = CommitInit
        \/ mode = "ring" /\ x = RingInit
        \/ mode = "switch" /\ x = SwitchInit
        \/ mode = "pressure" /\ x = PressureInit
        \/ mode = "cache" /\ x = CacheInit

\* BatchPages::reserve/map/retire and EngineBatchBackend::release. A ticket
\* reserves two pages before it writes the second. Tag is the incarnation.
Pool(i) ==
  \/ /\ x.phase[i] = "idle" /\ x.next <= 3
     /\ (IF Bug = "mappedOnly" THEN Cardinality(x.free) >= 1
         ELSE x.reserved[1-i] + (IF x.next=3 THEN 3 ELSE 2) <= 4)
     /\ \E p \in (IF Bug = "alias" THEN Pages ELSE x.free) :
          x' = [x EXCEPT !.phase[i] = "mapped", !.map[i] = {p}, !.free = @ \ {p},
                 !.next = @+1, !.ticket[i] = x.next, !.reserved[i] = IF x.next=3 THEN 3 ELSE 2,
                 !.tags[p] = x.next, !.graph[i] = IF Bug = "stale" THEN @ ELSE x.epoch[i]]
  \/ /\ x.phase[i] = "mapped"
     /\ \E p \in x.free :
          x' = [x EXCEPT !.phase[i] = "live", !.map[i] = @ \cup {p},
                 !.free = @ \ {p}, !.tags[p] = x.ticket[i]]
  \/ /\ x.phase[i] \in {"mapped","live"}
     /\ x' = [x EXCEPT !.phase[i] = "archive", !.pins = @ \cup {i}]
  \/ /\ x.phase[i] = "archive"
     /\ x' = [x EXCEPT !.phase[i] = "retiring", !.pins = @ \ {i}]
  \/ /\ (x.phase[i] = "retiring" \/ (Bug = "early" /\ x.phase[i] = "archive"))
     /\ x' = [x EXCEPT !.phase[i] = "idle", !.map[i] = {}, !.ticket[i] = 0,
              !.epoch[i] = @+1, !.reserved[i] = 0, !.free = @ \cup x.map[i]]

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
     /\ x' = [x EXCEPT !.phase = "proposal", !.de = x.pos+16, !.df = x.pos+16-2064]
  \/ /\ x.phase = "proposal"
     /\ \E w \in {1,16,32}, n \in {1,8,16,17,32} :
         /\ n <= w
         /\ x' = [x EXCEPT !.phase = "verify", !.width = w, !.rows = n,
              !.te = x.pos+(IF Bug="commitOnly" THEN n ELSE w), !.tf = x.pos+w-2304]
  \/ /\ x.phase = "verify"
     /\ x' = [x EXCEPT !.phase = "publish", !.pos = @+x.rows,
           !.de = Max(@, x.pos+x.rows), !.df = Max(@, x.pos+x.rows-2064)]
  \/ /\ x.phase = "publish"
     /\ \E p \in {3840,4087,4088,x.pos} :
          x' = [x EXCEPT !.phase = "rewind", !.pos = p,
           !.tf = IF x.te-p > 256 THEN p-2048 ELSE @,
           !.te = IF @-p > 256 THEN p+256 ELSE @]
  \/ /\ x.phase = "rewind"
     /\ x' = [x EXCEPT !.phase = "shed", !.draft = FALSE, !.df = x.pos]
  \/ /\ x.phase = "shed"
     /\ x' = [x EXCEPT !.phase = "done", !.draft = TRUE, !.de = x.pos+2064]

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

\* Normalized LOCAL units after safety margin. Concurrent growth costs
\* two units plus a replacement plane, with a final recheck before launch.
Pressure ==
  \/ /\ x.phase = "admit"
     /\ \E b \in {4,5,6} :
       LET fits == 5 + (IF Bug="peak" THEN 0 ELSE 1) <= b IN
       x' = [x EXCEPT !.budget = b, !.peak = IF fits THEN 6 ELSE 3,
                  !.phase = IF fits THEN "grow" ELSE "done"]
  \/ /\ x.phase = "grow"
     /\ \E ok \in BOOLEAN :
       x' = [x EXCEPT !.usage = IF ok THEN 5 ELSE 3, !.peak = 0,
                       !.phase = IF ok THEN "running" ELSE "done"]
  \/ /\ x.phase = "running"
     /\ \E b \in {3,4,6} :
       x' = [x EXCEPT !.budget = b, !.pressure = b < x.usage, !.phase = "check"]
  \/ /\ x.phase = "check"
     /\ x' = [x EXCEPT !.draft = ~x.pressure, !.usage = IF x.pressure THEN @-1 ELSE @,
                       !.phase = "fenced"]
  \/ /\ x.phase = "fenced"
     /\ x' = [x EXCEPT !.launch = x.usage <= x.budget, !.phase = "done"]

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

\* Coupled lifetime projection. Two interleaved page maps [1,3] and [2,4].
\* The last and first row straddling a page edge witness each half's tags.
\* A lease may be cancelled between the peer's walk and publication. Fencing
\* the shared launch precedes reclamation, even for a cancelled incarnation.
Tag(i,p) == <<1,i+1,Base(i)+(IF p<=2 THEN 0 ELSE 15)>>
Joined ==
  \/ /\ ~x.fence
     /\ x' = [x EXCEPT !.fence = TRUE,
          !.rows = [p \in Pages |-> Tag(x.owner[p],p)],
          !.phase = [i \in S |-> IF i \in x.cancelled THEN "retire" ELSE "walk"]]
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
        /\ x' = [x EXCEPT !.phase[i] = "archive", !.visible[i] = x.request[i],
                 !.pins = @ \cup {i}]
     \/ /\ x.phase[i] = "archive"
        /\ x' = [x EXCEPT !.phase[i] = "retire", !.pins = @ \ {i},
                           !.archived = @ \cup {x.request[i]}]
     \/ /\ x.phase[i] = "retire" /\ x.fence /\ i \notin x.pins
        /\ x' = [x EXCEPT !.phase[i] = "idle", !.leases = @ \ {i},
                           !.free = @ \cup {i+1,i+3}, !.visible[i] = 0]
  \/ /\ x.barrier /\ x.leases = {} /\ x.epoch = 1
     /\ x' = [x EXCEPT !.epoch = 2]

JoinedSafety == IF mode="joined" THEN
  /\ (x.epoch = 2 => x.leases = {} /\ x.fence /\ x.free = Pages /\ x.pins = {})
  /\ (x.free # {} => x.fence)
  /\ x.pins \subseteq x.leases
  /\ \A i \in S :
    /\ (i \in x.cancelled => x.visible[i]=0 /\ x.request[i] \notin x.archived)
    /\ (i \in x.leases => {i+1,i+3} \cap x.free = {})
    /\ (x.visible[i] # 0 => x.visible[i]=x.request[i] /\ i \in x.leases /\
          \A p \in {i+1,i+3} : x.rows[p]=Tag(i,p))
  ELSE TRUE

Terminal == CASE mode="joined" -> x.epoch=2
              [] mode="pool" -> x.next=4 /\ x.phase=Both("idle")
              [] mode="commit" -> x.phase=Both("done")
              [] mode="switch" -> x.queue= <<>> /\ x.leases={}
              [] OTHER -> x.phase="done"
Work == /\ UNCHANGED mode
        /\ CASE mode="joined" -> Joined
             [] mode="pool" -> \E i \in S : Pool(i)
             [] mode="commit" -> Verify \/ \E i \in S :
                    Prefill(i) \/ Walk(i) \/ Inject(i) \/ Publish(i) \/ Rewind(i) \/ Cancel(i)
             [] mode="ring" -> Ring
             [] mode="switch" -> Switch
             [] mode="cache" -> Cache
             [] OTHER -> Pressure
Next == Work \/ (Terminal /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Work)
RequestTerminates == <>Terminal
DrainCompletes == (IF mode \in {"switch","joined"} THEN x.barrier ELSE FALSE) ~> Terminal
DecodeProgress == \A i \in S : (IF mode="commit" THEN x.phase[i]="walk" ELSE FALSE)
                                  ~> (IF mode="commit" THEN x.phase[i]="done" ELSE TRUE)

NoAliasing == IF mode="pool" THEN x.map[0] \cap x.map[1] = {} ELSE TRUE
PageConservation == IF mode="pool" THEN
  /\ x.map[0] \cup x.map[1] \cup x.free = Pages
  /\ (x.map[0] \cup x.map[1]) \cap x.free = {} ELSE TRUE
ArchivePinSound == IF mode="pool" THEN \A i \in x.pins : x.map[i] # {} ELSE TRUE
AggregateCapacity == IF mode="pool" THEN x.reserved[0]+x.reserved[1] <= 4 ELSE TRUE
ReservationSound == CASE mode="pool" -> \A i \in S : Cardinality(x.map[i]) <= x.reserved[i]
                     [] mode="commit" -> \A i \in S : x.high[i] <= Base(i)+16
                     [] OTHER -> TRUE
GraphLifetime == IF mode="pool" THEN \A i \in S : x.phase[i] # "idle" => x.graph[i]=x.epoch[i] ELSE TRUE
CrossSlotIsolation == CASE mode="pool" -> \A i \in S : \A p \in x.map[i] : x.tags[p]=x.ticket[i]
  [] mode="commit" -> \A i \in S : x.tag[i] \in {<<>>,<<1,i+1,Base(i)>>}
  [] OTHER -> TRUE
FeatureIsolation == IF mode="commit" THEN \A i \in S : x.feature[i] \in {-1,i*16} ELSE TRUE
CommitSound == IF mode="commit" THEN \A i \in S : x.published[i]>0 =>
              x.pos[i]=Base(i)+x.inputs[i] /\ x.inputs[i]<=x.accepted[i] ELSE TRUE
CancellationSafe == IF mode="commit" THEN \A i \in x.cancelled : x.published[i]=0 ELSE TRUE
PublishedMonotonic == IF mode="commit" THEN \A i \in S : x.published[i]<=x.inputs[i] ELSE TRUE
RNGIsolation == IF mode="commit" THEN x.rng=x.drawn ELSE TRUE
TargetRingSound == IF mode="ring" THEN x.te-x.pos<=256 => x.tf<=x.pos-2048 ELSE TRUE
DraftRingSound == IF mode="ring" THEN x.draft /\ x.de-x.pos<=16 => x.df<=x.pos-2048 ELSE TRUE
CheckpointConsistent == IF mode="ring" THEN x.saved%256=0 /\ x.saved<=x.pos ELSE TRUE
LeaseSafety == IF mode="switch" THEN \A r \in x.leases : Model(r)=x.epoch ELSE TRUE
BarrierSafety == IF mode="switch" THEN ~x.bypass ELSE TRUE
ResizePeak == IF mode="pressure" THEN x.peak<=x.budget ELSE TRUE
PressureStopsLaunch == IF mode="pressure" THEN x.launch => x.usage<=x.budget ELSE TRUE
DiskAtomicity == IF mode="cache" THEN x.visible=0 \/ (x.complete /\ x.visible=x.id) ELSE TRUE
ExceptionClean == CASE mode="commit" -> \A i \in x.cancelled : x.tag[i]= <<>> /\ x.inputs[i]=0
                    [] mode="cache" -> x.complete \/ x.visible=0
                    [] OTHER -> TRUE
=============================================================================
