(* Tests for I_MR_star: normal reads run through the spec's own operations,
   and the general guarantee of the get-guard (every write the session has
   observed on k is applied at the replica). *)
From Coq Require Import List Bool Arith PeanoNat.
Require Import KVS.KVStore KVS.I_MR_star.
Import ListNotations I_MR_star.

Arguments Nat.eq_dec : simpl never.

Ltac dec :=
  unfold getReq, getGuard, get, getRes, putReq, putGuard, put, rInit, cInit in *;
  repeat (progress cbn in *
          || rewrite Nat.eqb_refl in *
          || match goal with
             | H : ?a <> ?b |- context [Nat.eqb ?a ?b] =>
                 rewrite (proj2 (Nat.eqb_neq a b) H)
             | H : ?a <> ?b |- context [Nat.eqb ?b ?a] =>
                 rewrite (proj2 (Nat.eqb_neq b a) (not_eq_sym H))
             | |- context [Nat.eq_dec ?a ?b] =>
                 destruct (Nat.eq_dec a b) as [?Heq | ?Hne]; [try subst | ];
                 try congruence
             end).

(* Normal case: c reads w's write at r1, then reads at r2, which has also
   applied w's write. The read is allowed and returns w's value. *)
Lemma mr_star_normal_read_allowed :
  forall k v v0 w c r1 r2, w <> c0 ->
    let '(pw, _) := putReq k v w (cInit w) in
    let s1 := put k v pw w r1 (rInit r1 v0) in
    let s2 := put k v pw w r2 (rInit r2 v0) in
    let '(p1, sc) := getReq k c (cInit c) in
    let '(val, resp, _) := get k p1 c r1 s1 in
    let sc' := getRes k val resp c sc in
    let '(p2, _) := getReq k c sc' in
    getGuard k p2 c r2 s2 = true /\ fst (fst (get k p2 c r2 s2)) = v.
Proof. intros. dec; auto. Qed.

(* Normal case: reading the initial value does not block later reads: c reads the
   initial value at r1, then reads again at r2, also at its initial state. *)
Lemma mr_star_initial_then_initial_allowed :
  forall k v0 c r1 r2,
    let '(p1, sc) := getReq k c (cInit c) in
    let '(val, resp, _) := get k p1 c r1 (rInit r1 v0) in
    let sc' := getRes k val resp c sc in
    let '(p2, _) := getReq k c sc' in
    getGuard k p2 c r2 (rInit r2 v0) = true
    /\ fst (fst (get k p2 c r2 (rInit r2 v0))) = v0.
Proof. intros. dec; auto. Qed.

(* General guarantee: if the get-guard holds, every write the session has observed on k is
   in the replica's applied set A for k. *)
Lemma mr_star_getGuard_sound :
  forall k d c r s v c' t' d' A,
    s k = (v, c', t', d', A) ->
    getGuard k d c r s = true ->
    forall e, In e d -> In e A.
Proof.
  intros k d c r s v c' t' d' A Hs Hg [ce te] Hin.
  unfold getGuard in Hg. rewrite Hs in Hg.
  apply andb_prop in Hg as [Hsub _].
  unfold ct_subset in Hsub. rewrite forallb_forall in Hsub.
  apply Hsub, existsb_exists in Hin as [[ca ta] [HinA Heq]].
  cbn in Heq. apply andb_prop in Heq as [H1 H2].
  apply Nat.eqb_eq in H1, H2. subst. exact HinA.
Qed.

(* A put records itself in the applied set of its key. *)
Lemma mr_star_put_records_applied :
  forall k v t past c r s v' c' t' d' A',
    put k v (t, past) c r s k = (v', c', t', d', A') -> In (c, t) A'.
Proof.
  intros k v t past c r s v' c' t' d' A' H.
  unfold put in H. destruct (s k) as [[[[x1 x2] x3] x4] A].
  destruct (Nat.eq_dec k k) as [_ | n]; [|congruence].
  injection H as _ _ _ _ HA. subst A'. left. reflexivity.
Qed.
